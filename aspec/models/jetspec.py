# Copyright 2026 Ant Group Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

# Objective reimplemented from the public JetSpec paper (Hu et al., 2026,
# arXiv:2606.18394, Section 3.3 and Appendix D): temperature-scaled forward KL
# between the frozen Target and the causal parallel Draft, with optional
# DFlash-style depth weighting and the T_KD^2 gradient scale. Configuration,
# anchor sampling, masks, reductions and recovery stay in the ASpec DFlash path.
"""JetSpec causal-parallel Draft training objective."""

import math

import torch
import torch.nn.functional as F

from aspec.models.dflash import DFlashModel
from aspec.models.ops.jetspec_kl import (
    _backward_from_logits,
    _forward_from_logits,
    use_fused_jetspec_kl,
)

_MIN_TEMPERATURE = 1e-6
_MAX_TEMPERATURE = math.sqrt(torch.finfo(torch.float32).max)
# Bound the retained teacher logits: 1920 active rows x 151936 vocabulary at
# BF16 is about 0.58 GB, while much longer selections fall back to recompute.
TEACHER_LOGITS_BUDGET_BYTES = 4 * 1024**3


def _projection_dtype(hidden, weight=None):
    """Dtype ``F.linear`` produces for the teacher projection.

    Autocast never narrows float64, so a float64 operand keeps the projection
    in float64 regardless of the autocast dtype. Without autocast the result is
    the usual dtype promotion of the two operands.
    """
    if hidden.dtype == torch.float64 or (
        weight is not None and weight.dtype == torch.float64
    ):
        return torch.float64
    device_type = hidden.device.type
    if torch.is_autocast_enabled(device_type):
        return torch.get_autocast_dtype(device_type)
    if weight is None:
        return hidden.dtype
    return torch.promote_types(hidden.dtype, weight.dtype)


def should_retain_teacher_logits(rows, vocab, dtype,
                                 budget_bytes=TEACHER_LOGITS_BUDGET_BYTES):
    if isinstance(rows, bool) or isinstance(vocab, bool):
        raise ValueError("teacher-logit retention needs integer row/vocabulary counts")
    rows, vocab = int(rows), int(vocab)
    if rows < 0 or vocab < 1:
        raise ValueError("teacher-logit retention needs rows >= 0 and vocab >= 1")
    if not isinstance(dtype, torch.dtype) or not dtype.is_floating_point:
        raise ValueError("teacher-logit retention needs a floating-point dtype")
    if budget_bytes <= 0:
        return False
    element_size = torch.finfo(dtype).bits // 8
    return rows > 0 and rows * vocab * element_size <= budget_bytes


class _ChunkedForwardKL(torch.autograd.Function):
    """Forward KL whose full-vocabulary intermediates are recomputed in backward.

    Saving ``log_q``/``log_p`` per chunk would keep O(tokens * vocabulary) FP32
    state alive until backward. The custom backward instead retains the existing
    Draft logits and teacher hidden states, then recomputes one chunk at a time.

    ``retain_teacher`` stores the BF16 teacher logits within the caller's budget
    so backward can skip the frozen teacher projection. ``fused`` replaces the
    FP32 ``log_softmax``/``kl_div`` chunks with the tiled Triton epilogue.
    """

    @staticmethod
    def forward(ctx, draft_logits, hidden, lm_head_weight, temperature, chunk_rows,
                active, retain_teacher, fused):
        device_type = hidden.device.type
        ctx.autocast_enabled = torch.is_autocast_enabled(device_type)
        ctx.autocast_dtype = torch.get_autocast_dtype(device_type)
        rows = draft_logits.shape[0]
        vocabulary = draft_logits.shape[1]
        projected_dtype = _projection_dtype(hidden, lm_head_weight)
        if fused:
            if not draft_logits.is_cuda:
                raise ValueError("fused JetSpec KL requires CUDA logits")
            if draft_logits.dtype != torch.bfloat16 or projected_dtype != torch.bfloat16:
                raise ValueError("fused JetSpec KL requires BF16 draft/teacher logits")
            if not draft_logits.is_contiguous():
                raise ValueError("fused JetSpec KL requires contiguous draft logits")
        kl = torch.zeros(rows, dtype=torch.float32, device=draft_logits.device)
        teacher_buffer = None
        if retain_teacher:
            teacher_buffer = torch.empty(
                (active.numel(), vocabulary), dtype=projected_dtype,
                device=draft_logits.device,
            )
        norms = None
        if fused:
            norms = torch.empty((active.numel(), 4), dtype=torch.float32,
                                device=draft_logits.device)
        # Autocast leaves FP64 (and other non-narrowed) projections at their
        # input dtype, so the direct-buffer GEMM only serves projections that
        # already have the buffer dtype; everything else keeps the reference
        # projection and copies the result in.
        direct_projection = (
            teacher_buffer is not None
            and hidden.dtype == projected_dtype
            and lm_head_weight.dtype == projected_dtype
        )
        for start in range(0, active.numel(), chunk_rows):
            row_ids = active[start:start + chunk_rows]
            stop = start + row_ids.numel()
            chunk_hidden = hidden.index_select(0, row_ids)
            if direct_projection:
                # Write the projection straight into the retained buffer: no
                # chunk-sized temporary and no extra device-to-device copy.
                target_logits = teacher_buffer[start:stop]
                torch.mm(chunk_hidden, lm_head_weight.t(), out=target_logits)
            else:
                target_logits = F.linear(chunk_hidden, lm_head_weight)
                if teacher_buffer is not None:
                    teacher_buffer[start:stop] = target_logits
            draft_chunk = draft_logits.index_select(0, row_ids)
            if fused:
                chunk, chunk_norms = _forward_from_logits(
                    draft_chunk, target_logits, temperature
                )
                norms[start:stop] = chunk_norms
                kl.index_put_((row_ids,), chunk)
            else:
                log_p = F.log_softmax(target_logits.float() / temperature, dim=-1)
                log_q = F.log_softmax(draft_chunk.float() / temperature, dim=-1)
                chunk = F.kl_div(log_q, log_p, reduction="none", log_target=True).sum(-1)
                kl.index_put_((row_ids,), chunk * (temperature * temperature))
        saved = [draft_logits, hidden, lm_head_weight, active]
        if teacher_buffer is not None:
            saved.append(teacher_buffer)
        if norms is not None:
            saved.append(norms)
        ctx.save_for_backward(*saved)
        ctx.temperature = temperature
        ctx.chunk_rows = chunk_rows
        ctx.retain_teacher = retain_teacher
        ctx.fused = fused
        return kl

    @staticmethod
    def backward(ctx, grad_kl):
        saved = ctx.saved_tensors
        draft_logits, hidden, lm_head_weight, active = saved[:4]
        cursor = 4
        teacher_buffer = None
        if ctx.retain_teacher:
            teacher_buffer = saved[cursor]
            cursor += 1
        norms = None
        if ctx.fused:
            norms = saved[cursor]
        temperature = ctx.temperature
        gradient = torch.zeros_like(draft_logits)
        with torch.autocast(
            device_type=hidden.device.type,
            dtype=ctx.autocast_dtype,
            enabled=ctx.autocast_enabled,
        ):
            for start in range(0, active.numel(), ctx.chunk_rows):
                row_ids = active[start:start + ctx.chunk_rows]
                stop = start + row_ids.numel()
                if teacher_buffer is not None:
                    target_logits = teacher_buffer[start:stop]
                else:
                    target_logits = F.linear(
                        hidden.index_select(0, row_ids), lm_head_weight
                    )
                draft_chunk = draft_logits.index_select(0, row_ids)
                scale = grad_kl.index_select(0, row_ids).float()
                if ctx.fused:
                    gradient.index_put_(
                        (row_ids,),
                        _backward_from_logits(
                            draft_chunk, target_logits, norms[start:stop],
                            scale, temperature,
                        ),
                    )
                else:
                    p = F.softmax(target_logits.float() / temperature, dim=-1)
                    q = F.softmax(draft_chunk.float() / temperature, dim=-1)
                    gradient.index_put_(
                        (row_ids,),
                        ((q - p) * temperature * scale.unsqueeze(-1)).to(
                            gradient.dtype
                        ),
                    )
        return gradient, None, None, None, None, None, None, None


class JetSpecModel(DFlashModel):
    """DFlash block head with causal intra-block attention and forward KL."""

    def __init__(self, *args, distillation_temperature=1.0, kl_chunk_rows=256,
                 teacher_logits_budget_bytes=TEACHER_LOGITS_BUDGET_BYTES, **kwargs):
        # Main JetSpec results use uniform per-position weights (gamma = 0).
        kwargs.setdefault("loss_decay_gamma", 0.0)
        super().__init__(*args, **kwargs)
        config = getattr(self.draft_model, "config", None)
        if not bool(getattr(config, "is_causal", False)):
            raise ValueError("JetSpec requires Draft config is_causal=true")
        if getattr(config, "architectures", None) != ["JetSpecDraftModel"]:
            raise ValueError("JetSpecModel requires a JetSpecDraftModel config")
        if self.mtp_conditioning is not None:
            raise ValueError("JetSpec does not use the native-MTP conditioning contract")
        if self.loss_objective != "decay":
            raise ValueError("JetSpec supports the decay/uniform weighting objective only")
        if self.ce_loss_alpha != 0 or self.l1_loss_alpha != 0:
            raise ValueError("JetSpec replaces CE/L1 with forward KL; set both alphas to zero")
        if self.prediction_start != 1:
            raise ValueError("JetSpec supervises the suffix after the anchor position")
        temperature = float(distillation_temperature)
        if (isinstance(distillation_temperature, bool)
                or not isinstance(distillation_temperature, (int, float))
                or not math.isfinite(temperature)
                or not _MIN_TEMPERATURE <= temperature <= _MAX_TEMPERATURE):
            raise ValueError(
                "JetSpec distillation_temperature must be finite and in "
                f"[{_MIN_TEMPERATURE:g}, {_MAX_TEMPERATURE:g}] so its squared "
                "FP32 scale is finite"
            )
        self.distillation_temperature = temperature
        if (isinstance(kl_chunk_rows, bool) or not isinstance(kl_chunk_rows, int)
                or kl_chunk_rows < 1):
            raise ValueError("JetSpec kl_chunk_rows must be a positive integer")
        self.kl_chunk_rows = int(kl_chunk_rows)
        if (isinstance(teacher_logits_budget_bytes, bool)
                or not isinstance(teacher_logits_budget_bytes, int)
                or teacher_logits_budget_bytes < 0):
            raise ValueError(
                "JetSpec teacher_logits_budget_bytes must be a non-negative "
                "integer; 0 disables teacher-logit retention"
            )
        self.teacher_logits_budget_bytes = int(teacher_logits_budget_bytes)
        self.last_kl_path = None
        if config is not None and hasattr(config, "block_size"):
            if int(config.block_size) != self.block_size:
                raise ValueError("JetSpec training block_size must match its Draft config")

    @property
    def uses_target_distribution(self) -> bool:
        return True

    @property
    def uses_target_hidden_states(self) -> bool:
        return True

    def _block_mask_options(self) -> dict:
        return {"is_causal": True}

    def _block_mask_options_for_layer(self, layer_id: int) -> dict:
        return {"is_causal": True}

    def _training_loss(
        self,
        *,
        logits,
        draft_hidden,
        target_ids,
        last_hidden_states,
        lm_head_weight,
        safe_label_indices,
        packed_context_positions,
        sequence_length,
        input_ids,
        anchor_positions,
        objective_weight_mask=None,
    ):
        if last_hidden_states is None:
            raise ValueError(
                "JetSpec forward KL requires Target last_hidden_states; set "
                "inference.store_last_hidden_states=true in the run config"
            )
        target_positions = (safe_label_indices - 1).clamp(min=0)
        aligned_hidden = self._align_target_hidden_states(
            last_hidden_states,
            target_positions,
            global_sequence_length=sequence_length,
            packed_context_positions=packed_context_positions,
        )
        vocabulary = logits.size(-1)
        draft_logits = logits.reshape(-1, vocabulary)
        flat_hidden = aligned_hidden.detach().reshape(-1, aligned_hidden.size(-1))
        if flat_hidden.size(0) != draft_logits.size(0):
            raise ValueError("JetSpec teacher rows do not match Draft logits")
        rows = draft_logits.size(0)
        active = (
            torch.arange(rows, device=draft_logits.device)
            if objective_weight_mask is None
            else (objective_weight_mask.reshape(-1) > 0).nonzero(as_tuple=False).flatten()
        )
        # The custom backward recomputes one chunk at a time, so neither the
        # forward nor the saved state keeps every full-vocabulary chunk alive.
        # Retaining BF16 teacher logits within the budget skips the backward
        # teacher projection; the tiled epilogue replaces the FP32 softmax/KL.
        projected_dtype = _projection_dtype(flat_hidden, lm_head_weight)
        # Held-out evaluation runs this forward under no_grad, where a retained
        # teacher buffer would never be read by a backward.
        retain_teacher = (
            torch.is_grad_enabled()
            and draft_logits.requires_grad
            and should_retain_teacher_logits(
                active.numel(), vocabulary, projected_dtype,
                self.teacher_logits_budget_bytes,
            )
        )
        fused = use_fused_jetspec_kl(
            draft_logits, lm_head_weight, projected_dtype,
            self.distillation_temperature,
        )
        self.last_kl_path = (
            ("tiled" if fused else "reference")
            + ("+retained" if retain_teacher else "+recompute")
        )
        kl = _ChunkedForwardKL.apply(
            draft_logits,
            flat_hidden,
            lm_head_weight.detach(),
            self.distillation_temperature,
            self.kl_chunk_rows,
            active,
            retain_teacher,
            fused,
        )
        return kl, kl, logits

