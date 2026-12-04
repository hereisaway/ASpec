# Copyright 2026 Ant Group Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Tiled FP32 forward-KL epilogue for JetSpec with recomputation.

The PyTorch chunked implementation stays the numerical reference and the
fallback for CPU, non-BF16 or unavailable Triton.  The fused path streams the
vocabulary once to collect per-row statistics, merges them, and writes
``(q - p) * T * grad`` during backward.  It avoids materializing FP32
``log_p``/``log_q`` tiles and reduces the per-chunk elementwise kernel count.

Statistics are stored per (row, vocabulary tile) as

    mt, A, md, Zq, D

with ``A = sum exp((t - mt)/T)``, ``Zq = sum exp((d - md)/T)`` and
``D = sum exp((t - mt)/T) * (t - d)``.  The per-row forward KL follows as

    KL = D / (A*T) + (md - mt)/T - log(A) + log(Zq)

which keeps the large ``sum e*t`` and ``sum e*d`` terms out of the subtraction.
"""

from __future__ import annotations

import math

import torch
from torch.autograd.function import once_differentiable

try:  # Triton is optional for CPU planning/tests.
    import triton
    import triton.language as tl

    _TRITON_IMPORT_ERROR: BaseException | None = None
except Exception as exc:  # pragma: no cover - exercised by CPU fallback tests
    triton = None
    tl = None
    _TRITON_IMPORT_ERROR = exc

_BLOCK = 4096
_STATS = 5


def _triton_unavailable() -> bool:
    return _TRITON_IMPORT_ERROR is not None or triton is None


if not _triton_unavailable():

    @triton.jit(do_not_specialize=["temperature"])
    def _kl_stats(Teacher, Draft, Stats, V: tl.constexpr, TILES: tl.constexpr,
                  BLOCK: tl.constexpr, temperature):
        row, tile = tl.program_id(0), tl.program_id(1)
        row = row.to(tl.int64)
        cols = tile * BLOCK + tl.arange(0, BLOCK)
        valid = cols < V
        t = tl.load(Teacher + row * V + cols, mask=valid,
                    other=-float("inf")).to(tl.float32)
        d = tl.load(Draft + row * V + cols, mask=valid,
                    other=-float("inf")).to(tl.float32)
        inv_t = 1.0 / temperature
        mt, md = tl.max(t, 0), tl.max(d, 0)
        mt_safe = tl.where(mt == -float("inf"), 0.0, mt)
        md_safe = tl.where(md == -float("inf"), 0.0, md)
        et = tl.where(valid, tl.exp((t - mt_safe) * inv_t), 0.0)
        ed = tl.where(valid, tl.exp((d - md_safe) * inv_t), 0.0)
        # Form the per-element difference before weighting so the merged KL
        # never subtracts two large per-vocabulary sums.
        diff = tl.where(valid, t - d, 0.0)
        base = (row * TILES + tile) * 5
        tl.store(Stats + base, mt)
        tl.store(Stats + base + 1, tl.sum(et, 0))
        tl.store(Stats + base + 2, md)
        tl.store(Stats + base + 3, tl.sum(ed, 0))
        tl.store(Stats + base + 4, tl.sum(et * diff, 0))

    @triton.jit(do_not_specialize=["temperature"])
    def _kl_merge(Stats, Norms, Loss, TILES: tl.constexpr, BLOCK: tl.constexpr,
                  temperature):
        row = tl.program_id(0).to(tl.int64)
        idx = tl.arange(0, BLOCK)
        mask = idx < TILES
        base = (row * TILES + idx) * 5
        inv_t = 1.0 / temperature
        mt = tl.load(Stats + base, mask=mask, other=-float("inf"))
        a = tl.load(Stats + base + 1, mask=mask, other=0.0)
        md = tl.load(Stats + base + 2, mask=mask, other=-float("inf"))
        zq = tl.load(Stats + base + 3, mask=mask, other=0.0)
        diff = tl.load(Stats + base + 4, mask=mask, other=0.0)
        gmt = tl.max(mt, 0)
        gmd = tl.max(md, 0)
        gmt_safe = tl.where(gmt == -float("inf"), 0.0, gmt)
        gmd_safe = tl.where(gmd == -float("inf"), 0.0, gmd)
        scale_t = tl.where(mt == -float("inf"), 0.0,
                           tl.exp((mt - gmt_safe) * inv_t))
        scale_d = tl.where(md == -float("inf"), 0.0,
                           tl.exp((md - gmd_safe) * inv_t))
        total = tl.sum(a * scale_t, 0)
        zq_total = tl.sum(zq * scale_d, 0)
        diff_total = tl.sum(diff * scale_t, 0)
        # A zero-mass row has an invalid (all -inf) teacher distribution. Store
        # NaN for its normalizers so the loss and the backward probabilities stay
        # NaN, as the PyTorch reference does, instead of a silent zero.
        total_safe = tl.where(total > 0.0, total, float("nan"))
        zq_safe = tl.where(zq_total > 0.0, zq_total, float("nan"))
        kl = (diff_total * inv_t / total_safe + (gmd_safe - gmt_safe) * inv_t
              - tl.log(total_safe) + tl.log(zq_safe))
        # Every tile covers at least one vocabulary column, so a zero-mass row
        # means an invalid (all -inf) teacher distribution. Letting the NaN
        # propagate matches the PyTorch log_softmax/kl_div reference.
        loss = kl * temperature * temperature
        tl.store(Loss + row, loss)
        tl.store(Norms + row * 4, gmt_safe)
        tl.store(Norms + row * 4 + 1, total_safe)
        tl.store(Norms + row * 4 + 2, gmd_safe)
        tl.store(Norms + row * 4 + 3, zq_safe)

    @triton.jit(do_not_specialize=["temperature"])
    def _kl_backward(Teacher, Draft, Norms, Grad, Dlogits, V: tl.constexpr,
                     BLOCK: tl.constexpr, temperature):
        row, tile = tl.program_id(0), tl.program_id(1)
        row = row.to(tl.int64)
        cols = tile * BLOCK + tl.arange(0, BLOCK)
        valid = cols < V
        t = tl.load(Teacher + row * V + cols, mask=valid,
                    other=-float("inf")).to(tl.float32)
        d = tl.load(Draft + row * V + cols, mask=valid,
                    other=-float("inf")).to(tl.float32)
        gmt = tl.load(Norms + row * 4)
        total = tl.load(Norms + row * 4 + 1)
        gmd = tl.load(Norms + row * 4 + 2)
        zq = tl.load(Norms + row * 4 + 3)
        inv_t = 1.0 / temperature
        p = tl.where(valid, tl.exp((t - gmt) * inv_t) / total, 0.0)
        q = tl.where(valid, tl.exp((d - gmd) * inv_t) / zq, 0.0)
        scale = tl.load(Grad + row)
        tl.store(Dlogits + row * V + cols, (q - p) * temperature * scale,
                 mask=valid)


def use_fused_jetspec_kl(draft_logits, lm_head_weight, projected_dtype,
                         temperature) -> bool:
    """Whether the tiled forward-KL path can serve this training step.

    ``projected_dtype`` is the dtype ``F.linear`` produces for the teacher
    projection under the current autocast state, not necessarily the dtype of
    the stored teacher features.
    """
    return (
        not _triton_unavailable()
        and not torch.compiler.is_compiling()
        and draft_logits.is_cuda
        and lm_head_weight.is_cuda
        and draft_logits.device == lm_head_weight.device
        and draft_logits.dtype == torch.bfloat16
        and projected_dtype == torch.bfloat16
        and draft_logits.ndim == 2
        and lm_head_weight.ndim == 2
        and draft_logits.shape[1] == lm_head_weight.shape[0]
        and draft_logits.is_contiguous()
        and draft_logits.numel() > 0
        and math.isfinite(temperature)
        and temperature > 0.0
    )


def _validate(draft_logits, target_logits, temperature):
    if _triton_unavailable():
        raise ValueError("tiled JetSpec KL requires Triton") from _TRITON_IMPORT_ERROR
    if not draft_logits.is_cuda or not target_logits.is_cuda:
        raise ValueError("tiled JetSpec KL requires CUDA logits")
    if draft_logits.dtype != torch.bfloat16 or target_logits.dtype != torch.bfloat16:
        raise ValueError("tiled JetSpec KL requires BF16 logits")
    if draft_logits.device != target_logits.device:
        raise ValueError("draft and teacher logits must share a device")
    if draft_logits.shape != target_logits.shape:
        raise ValueError("draft and teacher logits must share shape")
    if draft_logits.ndim != 2 or draft_logits.numel() == 0:
        raise ValueError("tiled JetSpec KL requires nonempty 2D logits")
    if not draft_logits.is_contiguous() or not target_logits.is_contiguous():
        raise ValueError("tiled JetSpec KL requires contiguous logits")
    if target_logits.requires_grad:
        raise ValueError("tiled JetSpec KL requires frozen teacher logits")
    if not math.isfinite(temperature) or temperature <= 0.0:
        raise ValueError("tiled JetSpec KL requires a positive finite temperature")


def _forward_from_logits(draft_logits, target_logits, temperature):
    if _triton_unavailable():
        raise RuntimeError("tiled JetSpec KL requires Triton") from _TRITON_IMPORT_ERROR
    rows, vocab = draft_logits.shape
    tiles = triton.cdiv(vocab, _BLOCK)
    stats = torch.empty((rows, tiles, _STATS), device=draft_logits.device,
                        dtype=torch.float32)
    norms = torch.empty((rows, 4), device=draft_logits.device, dtype=torch.float32)
    loss = torch.empty((rows,), device=draft_logits.device, dtype=torch.float32)
    # Triton resolves its stream from the current device, so the launches must
    # run inside the tensors' device context on multi-GPU hosts.
    with torch.cuda.device(draft_logits.device):
        _kl_stats[(rows, tiles)](
            target_logits, draft_logits, stats, vocab, tiles, _BLOCK, temperature,
            enable_fp_fusion=False,
        )
        _kl_merge[(rows,)](
            stats, norms, loss, tiles, triton.next_power_of_2(tiles), temperature,
            enable_fp_fusion=False,
        )
    return loss, norms


def _backward_from_logits(draft_logits, target_logits, norms, grad_loss,
                          temperature):
    if _triton_unavailable():
        raise RuntimeError("tiled JetSpec KL requires Triton") from _TRITON_IMPORT_ERROR
    rows, vocab = draft_logits.shape
    dlogits = torch.empty_like(draft_logits)
    with torch.cuda.device(draft_logits.device):
        _kl_backward[(rows, triton.cdiv(vocab, _BLOCK))](
            target_logits, draft_logits, norms, grad_loss.contiguous(), dlogits,
            vocab, _BLOCK, temperature, enable_fp_fusion=False,
        )
    return dlogits


class _TiledKL(torch.autograd.Function):
    @staticmethod
    def forward(ctx, draft_logits, target_logits, temperature):
        _validate(draft_logits, target_logits, temperature)
        loss, norms = _forward_from_logits(draft_logits, target_logits, temperature)
        ctx.save_for_backward(draft_logits, target_logits, norms)
        ctx.temperature = temperature
        return loss

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_loss):
        draft_logits, target_logits, norms = ctx.saved_tensors
        dlogits = _backward_from_logits(
            draft_logits, target_logits, norms, grad_loss, ctx.temperature
        )
        return dlogits, None, None


def tiled_forward_kl_from_logits(draft_logits, target_logits, temperature):
    """Per-row forward KL ``T^2 * KL(softmax(t/T) || softmax(d/T))`` on CUDA BF16."""
    return _TiledKL.apply(draft_logits, target_logits, temperature)
