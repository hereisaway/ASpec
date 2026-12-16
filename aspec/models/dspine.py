# Copyright 2026 Ant Group Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

# Adapted from the public DSpine implementation (Tencent/DSpine, Apache-2.0)
# and the merged SpecForge DSpine training path (PR #965, corrected by PR #1038).
# Anchor sampling, block masks and the DFlash feature path stay in ASpec.
"""DSpine training objective on the DFlash block backbone."""

from __future__ import annotations

from typing import List, Optional, Tuple

import torch
import torch.nn.functional as F

from aspec.models.dflash import (
    DFlashModel,
    _create_dflash_dense_mask,
    _create_dflash_mask_mod,
)
from aspec.models.ops.flex_attention import compile_friendly_create_block_mask
from aspec.models.ops.fused_ce import ce_from_logits, use_fused_ce
from aspec.models.ops.loss import supports_sm90_tiled_l1, use_sm90_tiled_l1


def refinement_loss(
    *, scores: torch.Tensor, candidates: torch.Tensor,
    target_candidates: torch.Tensor, teacher_candidate_logits: torch.Tensor,
    proposal_labels: torch.Tensor, proposal_weights: torch.Tensor,
    proposal_supervised: torch.Tensor, ce_weight: float, mass_threshold: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor,
           torch.Tensor, torch.Tensor]:
    """Microbatch-wide refinement means, matching SpecForge #1038."""
    mass = target_candidates.sum(-1)
    covered = candidates == proposal_labels.unsqueeze(-1)
    ce_mask = covered.any(-1)
    ce_per = F.cross_entropy(
        scores.reshape(-1, candidates.shape[-1]),
        covered.long().argmax(-1).reshape(-1),
        reduction="none",
    ).reshape(proposal_labels.shape) * ce_mask
    # Full-vocabulary mass is only an eligibility check; the L1 target is the
    # conditional softmax over the gathered draft shortlist.
    conditional = torch.softmax(teacher_candidate_logits.float(), dim=-1)
    l1_mask = mass > mass_threshold
    l1_per = (
        (torch.softmax(scores, dim=-1) - conditional).abs().sum(-1) * l1_mask
    )
    ce_mass = (ce_mask * proposal_weights).sum()
    l1_mass = (l1_mask * proposal_weights).sum()
    ce_sum = (ce_per * proposal_weights).sum()
    l1_sum = (l1_per * proposal_weights).sum()
    ce_norm = (ce_mask * proposal_weights) / ce_mass.where(
        ce_mass > 0, torch.ones_like(ce_mass)
    )
    l1_norm = (l1_mask * proposal_weights) / l1_mass.where(
        l1_mass > 0, torch.ones_like(l1_mass)
    )
    ce_mean = (ce_per * ce_norm).sum()
    l1_mean = (l1_per * l1_norm).sum()
    refinement = (
        ce_weight * ce_mean + (1 - ce_weight) * l1_mean
    ) * proposal_supervised.float().sum()
    return (refinement, ce_sum, l1_sum, ce_mass, l1_mass, ce_mean, l1_mean)


class DSpineModel(DFlashModel):
    """Block-parallel DFlash backbone with adjacent injection and refinement."""

    _materialize_cpu_block_mask = True
    # Limit FlexAttention shape variants while skipping unused query blocks.
    _anchor_bucket_size = 64

    @property
    def uses_target_hidden_states(self) -> bool:
        # DSpine always needs the Target post-norm state for its teacher
        # distribution, even though it replaces the DFlash L1 term.
        return True

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        config = getattr(self.draft_model, "config", None)
        if getattr(config, "model_type", None) != "dspine":
            raise ValueError("DSpine training requires a DSpine draft config")
        if not hasattr(self.draft_model, "refine"):
            raise ValueError("DSpine training requires a DSpineDraftModel")
        if config.block_size != self.block_size:
            raise ValueError("DSpine training block_size must match its Draft config")
        if getattr(config, "is_causal", None) is not True:
            raise ValueError("DSpine requires causal draft attention")
        if self.mtp_conditioning is not None:
            raise ValueError("DSpine does not use the native-MTP conditioning contract")
        if self.draft_context_parallel_size != 1:
            raise NotImplementedError(
                "DSpine currently requires draft_context_parallel_size=1"
            )
        if self.loss_objective != "decay":
            raise ValueError("DSpine supports the decay weighting objective only")
        if self.ce_loss_alpha != 1 or self.l1_loss_alpha != 0:
            raise ValueError(
                "DSpine replaces the CE/L1 mix with its own objective; set "
                "ce_loss_alpha=1 and l1_loss_alpha=0"
            )
        self.l1_loss_backend = "torch"
        self.ce_loss_backend = "torch"
        self._reuse_context_teacher_projection = True

    def _project_teacher(self, last_hidden_states, lm_head_weight, target_indices, draft_logits):
        """Use the DSpark indexed L1 path when projecting the context saves rows."""
        batch, context, hidden = last_hidden_states.shape
        if (
            self._reuse_context_teacher_projection
            and 0 < batch * context < target_indices.numel()
            and not last_hidden_states.requires_grad
            and not lm_head_weight.requires_grad
            and last_hidden_states.device == lm_head_weight.device == draft_logits.device
            and last_hidden_states.dtype == lm_head_weight.dtype == draft_logits.dtype
            and supports_sm90_tiled_l1(draft_logits)
        ):
            # The same frozen head produces a contiguous table with the Draft
            # vocabulary. Check eligibility before allocating any teacher logits.
            table = F.linear(last_hidden_states.reshape(-1, hidden), lm_head_weight)
            # Flatten batch and context together for both L1 and the shortlist.
            offsets = torch.arange(batch, device=table.device) * context
            rows = target_indices + offsets[:, None, None]
            return table, rows.reshape(-1).contiguous()

        aligned = torch.gather(
            last_hidden_states, 1,
            target_indices.reshape(batch, -1, 1).expand(-1, -1, hidden),
        ).reshape(*draft_logits.shape[:-1], hidden)
        return F.linear(aligned, lm_head_weight), None

    def _prepare_draft_prefix(
        self, input_ids, last_hidden_states, attention_mask, draft_prefix,
        *packed_metadata,
    ):
        ctx_doc_ids, _, packed_context_positions, packed_document_lengths = packed_metadata
        if any(
            value is not None
            for value in (ctx_doc_ids, packed_context_positions, packed_document_lengths)
        ):
            raise NotImplementedError(
                "DSpine supports padded, non-packed inputs only; packed documents "
                "or sharded context are rejected before backbone execution"
            )
        return super()._prepare_draft_prefix(
            input_ids, last_hidden_states, attention_mask, draft_prefix,
            *packed_metadata,
        )

    def _backbone_ce(self, draft_logits, proposal_labels):
        vocab = draft_logits.shape[-1]
        flat_logits = draft_logits.reshape(-1, vocab)
        flat_targets = proposal_labels.reshape(-1)
        if use_fused_ce(flat_logits, flat_targets):
            nll, hits = ce_from_logits(flat_logits, flat_targets)
            self.ce_loss_backend = "tiled_fp32"
            return (
                nll.reshape(proposal_labels.shape),
                hits.reshape(proposal_labels.shape),
            )
        self.ce_loss_backend = "torch"
        ce = F.cross_entropy(flat_logits, flat_targets, reduction="none")
        return ce.reshape(proposal_labels.shape), None

    def _block_mask(self, anchors, keep, seq_len, batch, attention_mask=None):
        draft_len = anchors.shape[1] * self.block_size
        if anchors.device.type == "cuda" and self.attention_backend == "flex_attention":
            mask_mod = _create_dflash_mask_mod(
                anchor_positions=anchors,
                block_keep_mask=keep,
                ctx_len=seq_len,
                block_size=self.block_size,
                is_causal=True,
                attention_mask=attention_mask,
            )
            return compile_friendly_create_block_mask(
                mask_mod=mask_mod, B=batch, H=None,
                Q_LEN=draft_len, KV_LEN=seq_len + draft_len,
                device=anchors.device,
            ), None
        if self.attention_backend not in {"sdpa", "eager"}:
            raise NotImplementedError(
                "DSpine CPU/reference execution supports sdpa/eager only"
            )
        return None, _create_dflash_dense_mask(
            anchors, keep, seq_len, self.block_size, is_causal=True,
            attention_mask=attention_mask,
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        hidden_states_list: List[torch.Tensor] | torch.Tensor,
        loss_mask: torch.Tensor,
        lm_head_weight: torch.Tensor,
        last_hidden_states: Optional[torch.Tensor] = None,
        ctx_doc_ids: Optional[torch.Tensor] = None,
        base_position_ids: Optional[torch.Tensor] = None,
        packed_context_positions: Optional[torch.Tensor] = None,
        injected_anchors: Optional[torch.Tensor] = None,
        injected_keep_mask: Optional[torch.Tensor] = None,
        anchor_seed: Optional[int] = None,
        packed_document_lengths: Optional[tuple[int, ...]] = None,
        attention_mask: Optional[torch.Tensor] = None,
        draft_prefix=None,
        global_step: int = 0,
        total_steps: int | None = None,
        alignment_ce: Optional[torch.Tensor] = None,
        alignment_prepass: bool = False,
    ) -> Tuple[
        torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor,
        dict, Tuple[torch.Tensor, torch.Tensor],
    ] | tuple[torch.Tensor, torch.Tensor]:
        if alignment_prepass and torch.is_grad_enabled():
            raise ValueError("DSpine alignment prepass requires no_grad")
        if last_hidden_states is None:
            raise ValueError(
                "DSpine requires Target last_hidden_states for its teacher distribution"
            )
        self._prepare_draft_prefix(
            input_ids, last_hidden_states, attention_mask, draft_prefix,
            ctx_doc_ids, base_position_ids, packed_context_positions,
            packed_document_lengths,
        )
        bsz, seq_len = input_ids.shape
        device = input_ids.device
        anchors, keep = self._sample_anchor_positions(
            seq_len, loss_mask, device, ctx_doc_ids=ctx_doc_ids,
            injected_anchors=injected_anchors,
            injected_keep_mask=injected_keep_mask,
            anchor_seed=anchor_seed,
            packed_document_lengths=packed_document_lengths,
            attention_mask=attention_mask,
        )
        sampled_shape = anchors.shape
        # Only the padded sampler guarantees a single kept prefix per row.
        # Injected and per-document layouts can have holes between valid blocks.
        bucket = self._anchor_bucket_size
        if (
            self.training
            and injected_anchors is None
            and packed_document_lengths is None
            and sampled_shape[1] > bucket
        ):
            # One shape read per batch. Even an empty rank runs the backbone
            # with masked blocks so that gradient collectives stay aligned.
            used = int(keep.sum(dim=1).amax().item())
            rounded = max(1, (used + bucket - 1) // bucket) * bucket
            width = min(rounded, sampled_shape[1])
            anchors = anchors[:, :width]
            keep = keep[:, :width]
        n_blocks = anchors.shape[1]
        offsets = torch.arange(self.block_size, device=device).view(1, 1, -1)
        label_indices = anchors.unsqueeze(-1) + offsets
        safe_indices = label_indices.clamp(max=seq_len - 1)
        labels = torch.gather(
            input_ids.unsqueeze(1).expand(-1, n_blocks, -1), 2, safe_indices
        )
        supervised_mask = loss_mask
        if attention_mask is not None:
            supervised_mask = loss_mask * attention_mask.to(loss_mask.device)
        supervised = (
            (label_indices < seq_len)
            & keep.unsqueeze(-1)
            & (
                torch.gather(
                    supervised_mask.unsqueeze(1).expand(-1, n_blocks, -1),
                    2,
                    safe_indices,
                )
                > 0.5
            )
        )
        # The anchor row is context; only proposal positions 1..block_size-1 are supervised.
        supervised = supervised[..., 1:].int().cumprod(dim=-1).bool()
        weights = supervised.float()
        if self.loss_decay_gamma is not None and self.loss_decay_gamma > 0:
            proposal_depth = torch.arange(
                self.block_size - 1, device=device, dtype=torch.float32
            )
            weights = weights * torch.exp(-proposal_depth / self.loss_decay_gamma)

        if not bool(self.draft_model.transfer_ready):
            self.draft_model.initialize_transfer_space(lm_head_weight)
        context_feature = self.draft_model.extract_context_feature(hidden_states_list)
        noise = self._create_noise_embed(input_ids, anchors, keep)
        context_pos, draft_pos = self._create_position_ids(
            anchors, seq_len, base_position_ids=base_position_ids
        )
        block_mask, dense_mask = self._block_mask(
            anchors, keep, seq_len, bsz, attention_mask=attention_mask
        )
        beta, replacement_probability = self.draft_model.dspine_config.schedule(
            int(global_step), total_steps
        )
        replace = None
        if self.training and replacement_probability > 0:
            # Preserve per-row draws and the RNG state of subsequent batches.
            draws = torch.rand(sampled_shape, device=device)
            replace = (draws[:, :n_blocks] < replacement_probability) & keep
        output = self.draft_model(
            context_feature=context_feature,
            draft_position_ids=draft_pos,
            context_position_ids=context_pos,
            block_mask=block_mask,
            noise_embedding=noise,
            block_token_ids=labels,
            replace_mask=replace,
            draft_attention_mask=dense_mask,
        )

        proposal_labels = labels[..., 1:].reshape(-1, self.block_size - 1)
        proposal_weights = weights.reshape(-1, self.block_size - 1)
        proposal_supervised = supervised.reshape(-1, self.block_size - 1)
        hidden = output.hidden_states[..., 1:, :].reshape(
            -1, self.block_size - 1, output.hidden_states.shape[-1]
        )
        # Removing each anchor leaves a one-row gap between blocks. Pack the
        # proposals so linear can use one GEMM instead of a batch of tiny GEMMs.
        draft_logits = F.linear(hidden.contiguous(), lm_head_weight)
        ce_per_token, ce_hits = self._backbone_ce(
            draft_logits, proposal_labels
        )
        flat_weights = proposal_weights.reshape(-1)
        token_denominator = flat_weights.sum()
        ce = (ce_per_token * proposal_weights).sum()
        if alignment_prepass:
            # The trainer pools these two scalars over the entire DP/GAS window.
            # Both anchor selection and predecessor replacement have run already.
            return ce, token_denominator

        target_indices = (safe_indices[..., 1:] - 1).clamp_min(0)
        teacher_logits, teacher_rows = self._project_teacher(
            last_hidden_states, lm_head_weight, target_indices, draft_logits
        )
        teacher_probs = None
        teacher_norm = None
        if teacher_rows is not None or use_sm90_tiled_l1(draft_logits, teacher_logits):
            # Keep the Triton-dependent import out of CPU-only installs, as
            # DSpark does; the fallback must import and run without Triton.
            from aspec.models.ops.tiled_l1 import tiled_l1_from_logits

            # The tiled epilogue also returns the per-row teacher softmax
            # normalizers, so the shortlist mass below does not need a full
            # [rows, vocab] softmax.
            l1_per_token, teacher_norm = tiled_l1_from_logits(
                draft_logits, teacher_logits, target_indices=teacher_rows,
                return_teacher_norm=True,
            )
            self.l1_loss_backend = "tiled_fp32"
        else:
            teacher_probs = torch.softmax(teacher_logits.float(), dim=-1)
            draft_probs = torch.softmax(draft_logits.float(), dim=-1)
            l1_per_token = (draft_probs - teacher_probs).abs().sum(-1)
            self.l1_loss_backend = "torch"
        l1 = (l1_per_token * proposal_weights).sum()

        config = self.draft_model.dspine_config
        # Inference refines the draft's own shortlist; the teacher only supplies
        # probabilities for those candidate IDs.
        candidates = draft_logits.topk(config.top_k, dim=-1).indices
        pre_injection = output.pre_injection[..., 1:, :].reshape(
            -1, self.block_size - 1, output.pre_injection.shape[-1]
        )
        predecessors = labels[..., :-1].reshape(-1, self.block_size - 1)
        refined = self.draft_model.refine(pre_injection, predecessors)
        candidate_embeds = F.embedding(candidates, lm_head_weight)
        scores = torch.einsum(
            "...h,...kh->...k", refined, candidate_embeds
        ).float()
        if teacher_rows is None:
            teacher_candidate_logits = teacher_logits.gather(-1, candidates)
        else:
            rows = teacher_rows.view(*proposal_labels.shape, 1)
            teacher_candidate_logits = teacher_logits[rows, candidates]
        if teacher_norm is None:
            target_candidates = teacher_probs.gather(-1, candidates)
        else:
            # Reuse the tiled softmax normalizers so the shortlist mass matches
            # the softmax normalization without an extra log/exp rounding step
            # at the candidate-mass threshold.
            teacher_max, teacher_inv = teacher_norm.unbind(dim=-1)
            target_candidates = (
                (teacher_candidate_logits.float() - teacher_max.unsqueeze(-1)).exp()
                * teacher_inv.unsqueeze(-1)
            )
        (
            refinement, ref_ce_sum, ref_l1_sum, ref_ce_mass, ref_l1_mass,
            ref_ce_mean, ref_l1_mean,
        ) = refinement_loss(
            scores=scores,
            candidates=candidates,
            target_candidates=target_candidates,
            teacher_candidate_logits=teacher_candidate_logits,
            proposal_labels=proposal_labels,
            proposal_weights=proposal_weights,
            proposal_supervised=proposal_supervised,
            ce_weight=config.ce_weight,
            mass_threshold=config.candidate_mass_threshold,
        )

        reference_codes = F.embedding(
            proposal_labels, self.draft_model.transfer_codes
        ).float()
        layer_features = (
            output.layer_features[..., 1:, :]
            .permute(1, 2, 3, 0, 4)
            .reshape(-1, self.block_size - 1, output.layer_features.shape[0],
                     output.layer_features.shape[-1])
        )
        alignment = 1 - F.cosine_similarity(
            layer_features.float(), reference_codes.unsqueeze(2), dim=-1
        )
        alignment = (alignment.mean(dim=-1) * proposal_weights).sum()
        if alignment_ce is None:
            alignment_ce = ce.detach() / token_denominator.clamp_min(1e-12)
        alignment_ce = alignment_ce.detach()
        numerator = (
            config.ce_weight * ce
            + (1 - config.ce_weight) * l1
            + refinement
            + beta * alignment_ce * alignment
        )
        sequence_denominator = torch.tensor(
            float(bsz), device=device, dtype=numerator.dtype
        )
        loss = numerator / sequence_denominator

        with torch.no_grad():
            binary = proposal_supervised.float()
            support = binary.sum()
            count = support.clamp(min=1.0)
            if ce_hits is None:
                correct = (
                    (draft_logits.argmax(-1) == proposal_labels) & (binary > 0.5)
                )
            else:
                correct = (ce_hits > 0.5) & (binary > 0.5)
            accuracy = correct.float().sum() / count
            refined_candidates = candidates.gather(
                -1, scores.argmax(-1, keepdim=True)
            ).squeeze(-1)
            correct_refined = (refined_candidates == proposal_labels) & (binary > 0.5)
            count_pp = binary.sum(dim=0)
            loss_pp = (ce_per_token * binary).sum(dim=0) / count_pp.clamp(min=1.0)
            acc_pp = correct.float().sum(dim=0) / count_pp.clamp(min=1.0)
        loss_per_position = torch.cat(
            (loss_pp.new_zeros(1), loss_pp)
        )
        acc_per_position = torch.cat(
            (acc_pp.new_zeros(1), acc_pp)
        )
        count_per_position = torch.cat(
            (proposal_weights.new_zeros(1), count_pp)
        )
        components = {
            "dspine/loss": (numerator.detach(), sequence_denominator),
            "dspine/backbone_ce": (ce.detach(), token_denominator.detach()),
            "dspine/backbone_l1": (l1.detach(), token_denominator.detach()),
            "dspine/refinement_ce": (ref_ce_sum.detach(), ref_ce_mass),
            "dspine/refinement_l1": (ref_l1_sum.detach(), ref_l1_mass),
            "dspine/refinement_loss": (refinement.detach(), sequence_denominator),
            "dspine/refinement_ce_mean": (ref_ce_mean.detach(), torch.tensor(1.0, device=device)),
            "dspine/refinement_l1_mean": (ref_l1_mean.detach(), torch.tensor(1.0, device=device)),
            "dspine/backbone_acc": (correct.float().sum(), support),
            "dspine/refinement_acc": (correct_refined.float().sum(), support),
            "dspine/alignment_loss": (alignment.detach(), token_denominator.detach()),
            "dspine/alignment_ce": (
                alignment_ce * sequence_denominator,
                sequence_denominator,
            ),
            "dspine/replacement_probability": (
                torch.tensor(replacement_probability, device=device),
                torch.tensor(1.0, device=device),
            ),
        }
        return (
            loss, accuracy, loss_per_position, acc_per_position,
            count_per_position, components, (numerator, sequence_denominator.detach()),
        )
