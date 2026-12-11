# Copyright 2026 Ant Group Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Tiled full-vocabulary cross-entropy from already-materialized logits.

The caller owns the vocabulary projection.  This module only replaces the
``log_softmax``/``nll_loss`` epilogue and its backward, so algorithms whose
logits are not a plain ``F.linear`` (for example Domino's corrected logits)
can use the same tiled path.  The kernels follow the Medusa fused CE epilogue
in ``medusa_ce.py``; the PyTorch objective remains the numerical reference and
the fallback for CPU, non-BF16, unavailable Triton, compiling, or oversized
backward buffers.
"""

from __future__ import annotations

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

_BLOCK_N = 2048
_STATS = 5
_MIN_ROWS = 64
_MAX_EXACT_ARGMAX_VOCAB = 2**24
_DLOGITS_BUDGET_BYTES = 2 * 1024**3
_NUM_WARPS_N = 8
_NUM_WARPS_MERGE = 4


def _triton_unavailable() -> bool:
    return _TRITON_IMPORT_ERROR is not None or triton is None


def _is_compiling() -> bool:
    compiler = getattr(torch, "compiler", None)
    is_compiling = getattr(compiler, "is_compiling", None)
    return bool(is_compiling()) if is_compiling is not None else False


def _device_supported(device: torch.device) -> bool:
    try:
        return torch.cuda.get_device_capability(device) >= (8, 0)
    except Exception:  # pragma: no cover - defensive for unusual device stubs
        return False


def use_fused_ce(logits: torch.Tensor, targets: torch.Tensor) -> bool:
    """Whether the tiled CE epilogue can serve this full-vocabulary loss.

    ``logits`` must be a contiguous CUDA BF16 ``[rows, vocab]`` tensor and
    ``targets`` one int64 target per row.  The backward buffer is bounded so a
    long selection falls back instead of allocating an unbounded ``dlogits``.
    """
    return (
        not _triton_unavailable()
        and not _is_compiling()
        and logits.is_cuda
        and targets.is_cuda
        and logits.device == targets.device
        and logits.dtype is torch.bfloat16
        and logits.ndim == 2
        and logits.shape[0] >= _MIN_ROWS
        and 0 < logits.shape[1] <= _MAX_EXACT_ARGMAX_VOCAB
        and targets.dtype is torch.int64
        and targets.ndim == 1
        and targets.numel() == logits.shape[0]
        and logits.is_contiguous()
        and logits.shape[0] * logits.shape[1] * 2 <= _DLOGITS_BUDGET_BYTES
        and _device_supported(logits.device)
    )


if not _triton_unavailable():

    @triton.jit(do_not_specialize=["V"])
    def _ce_partials(
        Z,
        Targets,
        Partials,
        V,
        TILES: tl.constexpr,
        STATS: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        tile = tl.program_id(1).to(tl.int64)
        cols = tile * BLOCK_N + tl.arange(0, BLOCK_N).to(tl.int64)
        mask = cols < V
        z = tl.load(Z + row * V + cols, mask=mask, other=-float("inf")).to(tl.float32)
        tmax = tl.max(z, 0)
        tsum = tl.sum(tl.exp(z - tmax), 0)
        tsum = tl.where(tmax == -float("inf"), 0.0, tsum)
        local = tl.arange(0, BLOCK_N)
        arg_col = tile * BLOCK_N + tl.min(
            tl.where(z == tmax, local, BLOCK_N).to(tl.int32), 0
        ).to(tl.int64)
        # PyTorch argmax treats NaN as larger than every finite value and
        # returns the first NaN. Keep that column separately so a NaN row's
        # hit indicator matches the reference even though tl.max ignores NaN.
        nan_col = tl.min(tl.where(z != z, cols, V), 0)
        target = tl.load(Targets + row).to(tl.int64)
        target_val = tl.max(tl.where(cols == target, z, -float("inf")), 0)
        base = (row * TILES + tile) * STATS
        tl.store(Partials + base, tmax)
        tl.store(Partials + base + 1, tsum)
        tl.store(Partials + base + 2, arg_col.to(tl.float32))
        tl.store(Partials + base + 3, target_val)
        tl.store(Partials + base + 4, nan_col.to(tl.float32))

    @triton.jit
    def _merge_stats(
        Partials,
        RowMax,
        LogTotal,
        Nll,
        Hits,
        Targets,
        TILES: tl.constexpr,
        STATS: tl.constexpr,
        BLOCK_TILES: tl.constexpr,
        V: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        tile = tl.arange(0, BLOCK_TILES)
        valid = tile < TILES
        base = (row * TILES + tile) * STATS
        tmax = tl.load(Partials + base, mask=valid, other=-float("inf"))
        tsum = tl.load(Partials + base + 1, mask=valid, other=0.0)
        arg_col = tl.load(Partials + base + 2, mask=valid, other=float(V))
        target_val = tl.load(Partials + base + 3, mask=valid, other=-float("inf"))
        nan_col = tl.load(Partials + base + 4, mask=valid, other=float(V))

        row_max = tl.max(tmax, 0)
        total = tl.sum(
            tl.where(tmax == -float("inf"), 0.0, tsum * tl.exp(tmax - row_max)), 0
        )
        log_total = tl.log(total)

        best_val = tl.max(tmax, 0)
        best_col = tl.min(tl.where(tmax == best_val, arg_col, float(V)), 0)
        first_nan = tl.min(nan_col, 0)
        best_col = tl.where(first_nan < V, first_nan, best_col)
        # PyTorch's CE propagates NaN through the whole row, including when the
        # NaN sits in a final partial tile whose max is -inf. Make the row
        # normalizer NaN as well so the loss and every gradient in that row
        # stay NaN instead of the tile being dropped as empty.
        log_total = tl.where(first_nan < V, float("nan"), log_total)
        target = tl.load(Targets + row).to(tl.int64)
        tl.device_assert(
            (target >= 0) & (target < V),
            "fused CE target index out of vocabulary",
        )
        target_logit = tl.max(target_val, 0)
        # Keep the shifted normalization separate from row_max so large logits
        # do not lose log(total) to FP32 rounding.
        nll = (row_max - target_logit) + log_total
        hit = (best_col.to(tl.int64) == target).to(tl.float32)
        tl.store(RowMax + row, row_max)
        tl.store(LogTotal + row, log_total)
        tl.store(Nll + row, nll)
        tl.store(Hits + row, hit)

    @triton.jit(do_not_specialize=["V"])
    def _dlogits(
        Z,
        RowMax,
        LogTotal,
        Targets,
        Scale,
        DZ,
        V,
        TILES: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        tile = tl.program_id(1).to(tl.int64)
        cols = tile * BLOCK_N + tl.arange(0, BLOCK_N).to(tl.int64)
        mask = cols < V
        z = tl.load(Z + row * V + cols, mask=mask, other=-float("inf")).to(tl.float32)
        row_max = tl.load(RowMax + row)
        log_total = tl.load(LogTotal + row)
        scale = tl.load(Scale + row)
        target = tl.load(Targets + row).to(tl.int64)
        probs = tl.exp((z - row_max) - log_total)
        probs = tl.where(cols == target, probs - 1.0, probs)
        tl.store(
            DZ + row * V + cols,
            (probs * scale).to(tl.bfloat16),
            mask=mask,
        )

    @triton.jit(do_not_specialize=["V"])
    def _parts_ce_partials(
        Z,
        D,
        Targets,
        PartialsBase,
        PartialsCorrected,
        V,
        TILES: tl.constexpr,
        STATS: tl.constexpr,
        BLOCK_N: tl.constexpr,
        SUFFIX_START: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
        SUFFIX_LEN: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        tile = tl.program_id(1).to(tl.int64)
        cols = tile * BLOCK_N + tl.arange(0, BLOCK_N).to(tl.int64)
        mask = cols < V
        target = tl.load(Targets + row).to(tl.int64)
        pos = row % BLOCK_SIZE
        suffix = pos >= SUFFIX_START
        delta_row = tl.maximum(
            (row // BLOCK_SIZE) * SUFFIX_LEN + (pos - SUFFIX_START), 0
        )
        z = tl.load(Z + row * V + cols, mask=mask, other=-float("inf")).to(tl.float32)
        d = tl.load(D + delta_row * V + cols, mask=mask & suffix, other=0.0).to(tl.float32)
        # Match the reference add's BF16 rounding before the CE epilogue.
        zc = (z + d).to(tl.bfloat16).to(tl.float32)
        base = (row * TILES + tile) * STATS

        tmax = tl.max(z, 0)
        tsum = tl.sum(tl.exp(z - tmax), 0)
        tsum = tl.where(tmax == -float("inf"), 0.0, tsum)
        local = tl.arange(0, BLOCK_N)
        arg_col = tile * BLOCK_N + tl.min(
            tl.where(z == tmax, local, BLOCK_N).to(tl.int32), 0
        ).to(tl.int64)
        nan_col = tl.min(tl.where(z != z, cols, V), 0)
        target_val = tl.max(tl.where(cols == target, z, -float("inf")), 0)
        tl.store(PartialsBase + base, tmax)
        tl.store(PartialsBase + base + 1, tsum)
        tl.store(PartialsBase + base + 2, arg_col.to(tl.float32))
        tl.store(PartialsBase + base + 3, target_val)
        tl.store(PartialsBase + base + 4, nan_col.to(tl.float32))

        tmax = tl.max(zc, 0)
        tsum = tl.sum(tl.exp(zc - tmax), 0)
        tsum = tl.where(tmax == -float("inf"), 0.0, tsum)
        arg_col = tile * BLOCK_N + tl.min(
            tl.where(zc == tmax, local, BLOCK_N).to(tl.int32), 0
        ).to(tl.int64)
        nan_col = tl.min(tl.where(zc != zc, cols, V), 0)
        target_val = tl.max(tl.where(cols == target, zc, -float("inf")), 0)
        tl.store(PartialsCorrected + base, tmax)
        tl.store(PartialsCorrected + base + 1, tsum)
        tl.store(PartialsCorrected + base + 2, arg_col.to(tl.float32))
        tl.store(PartialsCorrected + base + 3, target_val)
        tl.store(PartialsCorrected + base + 4, nan_col.to(tl.float32))

    @triton.jit
    def _two_branch_merge_stats(
        PartialsBase,
        PartialsCorrected,
        RowMaxBase,
        LogTotalBase,
        NllBase,
        HitsBase,
        RowMaxCorrected,
        LogTotalCorrected,
        NllCorrected,
        HitsCorrected,
        Targets,
        TILES: tl.constexpr,
        STATS: tl.constexpr,
        BLOCK_TILES: tl.constexpr,
        V: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        target = tl.load(Targets + row).to(tl.int64)
        tl.device_assert(
            (target >= 0) & (target < V),
            "fused CE target index out of vocabulary",
        )
        tile = tl.arange(0, BLOCK_TILES)
        valid = tile < TILES
        base = (row * TILES + tile) * STATS

        tmax = tl.load(PartialsBase + base, mask=valid, other=-float("inf"))
        tsum = tl.load(PartialsBase + base + 1, mask=valid, other=0.0)
        arg_col = tl.load(PartialsBase + base + 2, mask=valid, other=float(V))
        target_val = tl.load(PartialsBase + base + 3, mask=valid, other=-float("inf"))
        nan_col = tl.load(PartialsBase + base + 4, mask=valid, other=float(V))
        row_max = tl.max(tmax, 0)
        total = tl.sum(
            tl.where(tmax == -float("inf"), 0.0, tsum * tl.exp(tmax - row_max)), 0
        )
        log_total = tl.log(total)
        best_val = tl.max(tmax, 0)
        best_col = tl.min(tl.where(tmax == best_val, arg_col, float(V)), 0)
        first_nan = tl.min(nan_col, 0)
        best_col = tl.where(first_nan < V, first_nan, best_col)
        log_total = tl.where(first_nan < V, float("nan"), log_total)
        target_logit = tl.max(target_val, 0)
        nll = (row_max - target_logit) + log_total
        hit = (best_col.to(tl.int64) == target).to(tl.float32)
        tl.store(RowMaxBase + row, row_max)
        tl.store(LogTotalBase + row, log_total)
        tl.store(NllBase + row, nll)
        tl.store(HitsBase + row, hit)

        tmax = tl.load(PartialsCorrected + base, mask=valid, other=-float("inf"))
        tsum = tl.load(PartialsCorrected + base + 1, mask=valid, other=0.0)
        arg_col = tl.load(PartialsCorrected + base + 2, mask=valid, other=float(V))
        target_val = tl.load(PartialsCorrected + base + 3, mask=valid, other=-float("inf"))
        nan_col = tl.load(PartialsCorrected + base + 4, mask=valid, other=float(V))
        row_max = tl.max(tmax, 0)
        total = tl.sum(
            tl.where(tmax == -float("inf"), 0.0, tsum * tl.exp(tmax - row_max)), 0
        )
        log_total = tl.log(total)
        best_val = tl.max(tmax, 0)
        best_col = tl.min(tl.where(tmax == best_val, arg_col, float(V)), 0)
        first_nan = tl.min(nan_col, 0)
        best_col = tl.where(first_nan < V, first_nan, best_col)
        log_total = tl.where(first_nan < V, float("nan"), log_total)
        target_logit = tl.max(target_val, 0)
        nll = (row_max - target_logit) + log_total
        hit = (best_col.to(tl.int64) == target).to(tl.float32)
        tl.store(RowMaxCorrected + row, row_max)
        tl.store(LogTotalCorrected + row, log_total)
        tl.store(NllCorrected + row, nll)
        tl.store(HitsCorrected + row, hit)

    @triton.jit(do_not_specialize=["V", "ActiveBase", "ActiveCorrected"])
    def _parts_dlogits(
        Z,
        D,
        RowMaxBase,
        LogTotalBase,
        RowMaxCorrected,
        LogTotalCorrected,
        Targets,
        ScaleBase,
        ScaleCorrected,
        DZ,
        DD,
        V,
        ActiveBase,
        ActiveCorrected,
        TILES: tl.constexpr,
        BLOCK_N: tl.constexpr,
        SUFFIX_START: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
        SUFFIX_LEN: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        tile = tl.program_id(1).to(tl.int64)
        cols = tile * BLOCK_N + tl.arange(0, BLOCK_N).to(tl.int64)
        mask = cols < V
        target = tl.load(Targets + row).to(tl.int64)
        pos = row % BLOCK_SIZE
        suffix = pos >= SUFFIX_START
        delta_row = tl.maximum(
            (row // BLOCK_SIZE) * SUFFIX_LEN + (pos - SUFFIX_START), 0
        )
        z = tl.load(Z + row * V + cols, mask=mask, other=-float("inf")).to(tl.float32)
        d = tl.load(D + delta_row * V + cols, mask=mask & suffix, other=0.0).to(tl.float32)
        zc = (z + d).to(tl.bfloat16).to(tl.float32)

        scale_base = tl.load(ScaleBase + row)
        probs = tl.exp((z - tl.load(RowMaxBase + row)) - tl.load(LogTotalBase + row))
        probs = tl.where(cols == target, probs - 1.0, probs)
        # Only a branch whose output was never consumed is skipped. A branch
        # that participates with a zero upstream weight must still propagate a
        # NaN row exactly like the reference CE backward (0 * NaN = NaN).
        dbase = tl.where(ActiveBase != 0, probs * scale_base, 0.0)
        scale_corrected = tl.load(ScaleCorrected + row)
        probs = tl.exp((zc - tl.load(RowMaxCorrected + row))
                       - tl.load(LogTotalCorrected + row))
        probs = tl.where(cols == target, probs - 1.0, probs)
        dcorr = tl.where(ActiveCorrected != 0, probs * scale_corrected, 0.0)
        tl.store(DZ + row * V + cols, (dbase + dcorr).to(tl.bfloat16), mask=mask)
        tl.store(DD + delta_row * V + cols, dcorr.to(tl.bfloat16), mask=mask & suffix)

else:  # pragma: no cover - CPU import path
    _ce_partials = _merge_stats = _dlogits = None
    _parts_ce_partials = _two_branch_merge_stats = _parts_dlogits = None


class _CEFromLogits(torch.autograd.Function):
    @staticmethod
    def forward(ctx, logits: torch.Tensor, targets: torch.Tensor):
        rows, vocab = logits.shape
        tiles = triton.cdiv(vocab, _BLOCK_N)
        block_tiles = triton.next_power_of_2(tiles)
        merge_warps = _NUM_WARPS_MERGE if block_tiles >= 32 else 1
        partials = torch.empty((rows, tiles, _STATS), device=logits.device,
                               dtype=torch.float32)
        row_max = torch.empty((rows,), device=logits.device, dtype=torch.float32)
        log_total = torch.empty((rows,), device=logits.device, dtype=torch.float32)
        nll = torch.empty((rows,), device=logits.device, dtype=torch.float32)
        hits = torch.empty((rows,), device=logits.device, dtype=torch.float32)

        with torch.cuda.device(logits.device):
            _ce_partials[(rows, tiles)](
                logits,
                targets,
                partials,
                vocab,
                tiles,
                _STATS,
                _BLOCK_N,
                num_warps=_NUM_WARPS_N,
                enable_fp_fusion=False,
            )
            _merge_stats[(rows,)](
                partials,
                row_max,
                log_total,
                nll,
                hits,
                targets,
                tiles,
                _STATS,
                block_tiles,
                vocab,
                num_warps=merge_warps,
                debug=True,
                enable_fp_fusion=False,
            )

        ctx.save_for_backward(logits, targets, row_max, log_total)
        ctx.mark_non_differentiable(hits)
        return nll, hits

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_nll, grad_hits):
        del grad_hits
        logits, targets, row_max, log_total = ctx.saved_tensors
        if grad_nll is None:
            return None, None
        grad_nll = grad_nll.contiguous()
        rows, vocab = logits.shape
        tiles = triton.cdiv(vocab, _BLOCK_N)
        dlogits = torch.empty_like(logits)
        with torch.cuda.device(logits.device):
            _dlogits[(rows, tiles)](
                logits,
                row_max,
                log_total,
                targets,
                grad_nll,
                dlogits,
                vocab,
                tiles,
                _BLOCK_N,
                num_warps=_NUM_WARPS_N,
                enable_fp_fusion=False,
            )
        return dlogits, None


def ce_from_logits(logits: torch.Tensor, targets: torch.Tensor):
    """Per-row tiled CE from BF16 logits.

    Returns ``(nll, hits)`` where ``nll`` is FP32 and differentiable and
    ``hits`` is FP32 ``{0, 1}`` and detached.  The caller owns any mean/sum
    normalization and must use :func:`use_fused_ce` before calling this.
    """
    if _triton_unavailable():
        raise RuntimeError(
            "fused CE from logits requires Triton; use the PyTorch reference"
        ) from _TRITON_IMPORT_ERROR
    if not use_fused_ce(logits, targets):
        raise ValueError("logits/targets do not satisfy the fused CE contract")
    if not targets.is_contiguous():
        targets = targets.contiguous()
    return _CEFromLogits.apply(logits, targets)


def use_parts_ce(
    base_logits: torch.Tensor,
    delta: torch.Tensor,
    targets: torch.Tensor,
    *,
    suffix_start: int,
    block_size: int,
) -> bool:
    """Whether ``base_logits + delta`` can feed CE without materializing it.

    ``base_logits`` is ``[rows, vocab]`` with ``rows`` a multiple of
    ``block_size``; ``delta`` holds only the corrected suffix rows in block
    order, ``[(rows // block_size) * suffix_len, vocab]``.
    """
    # Validate the layout before the modulo; block_size=0 would otherwise raise
    # ZeroDivisionError and suffix_start<0 would map delta rows past the kernel.
    # Keeping these checks device-independent lets the CPU contract tests cover
    # the same shape predicate as the gated GPU path.
    if block_size <= 0 or not 0 <= suffix_start < block_size:
        return False
    if base_logits.ndim != 2 or base_logits.shape[0] % block_size != 0:
        return False
    suffix_len = block_size - suffix_start
    expected_delta_rows = (base_logits.shape[0] // block_size) * suffix_len
    if not (
        delta.is_cuda
        and delta.device == base_logits.device
        and delta.dtype is base_logits.dtype
        and delta.ndim == 2
        and delta.shape == (expected_delta_rows, base_logits.shape[1])
        and delta.is_contiguous()
    ):
        return False
    if not use_fused_ce(base_logits, targets):
        return False
    return (
        (base_logits.shape[0] + delta.shape[0]) * base_logits.shape[1] * 2
        <= _DLOGITS_BUDGET_BYTES
    )


class _PartsCEFromLogits(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        base_logits: torch.Tensor,
        delta: torch.Tensor,
        targets: torch.Tensor,
        suffix_start: int,
        block_size: int,
    ):
        suffix_len = block_size - suffix_start
        rows, vocab = base_logits.shape
        tiles = triton.cdiv(vocab, _BLOCK_N)
        block_tiles = triton.next_power_of_2(tiles)
        merge_warps = _NUM_WARPS_MERGE if block_tiles >= 32 else 1
        partials_base = torch.empty((rows, tiles, _STATS), device=base_logits.device,
                                    dtype=torch.float32)
        partials_corrected = torch.empty_like(partials_base)
        row_max_base = torch.empty((rows,), device=base_logits.device, dtype=torch.float32)
        log_total_base = torch.empty((rows,), device=base_logits.device, dtype=torch.float32)
        nll_base = torch.empty((rows,), device=base_logits.device, dtype=torch.float32)
        hits_base = torch.empty((rows,), device=base_logits.device, dtype=torch.float32)
        row_max_corrected = torch.empty_like(row_max_base)
        log_total_corrected = torch.empty_like(log_total_base)
        nll_corrected = torch.empty_like(nll_base)
        hits_corrected = torch.empty_like(hits_base)

        with torch.cuda.device(base_logits.device):
            _parts_ce_partials[(rows, tiles)](
                base_logits,
                delta,
                targets,
                partials_base,
                partials_corrected,
                vocab,
                tiles,
                _STATS,
                _BLOCK_N,
                suffix_start,
                block_size,
                suffix_len,
                num_warps=_NUM_WARPS_N,
                enable_fp_fusion=False,
            )
            _two_branch_merge_stats[(rows,)](
                partials_base,
                partials_corrected,
                row_max_base,
                log_total_base,
                nll_base,
                hits_base,
                row_max_corrected,
                log_total_corrected,
                nll_corrected,
                hits_corrected,
                targets,
                tiles,
                _STATS,
                block_tiles,
                vocab,
                num_warps=merge_warps,
                debug=True,
                enable_fp_fusion=False,
            )

        ctx.save_for_backward(
            base_logits,
            delta,
            targets,
            row_max_base,
            log_total_base,
            row_max_corrected,
            log_total_corrected,
        )
        ctx.suffix_start = suffix_start
        ctx.block_size = block_size
        # Keep unused outputs' gradients as None so backward can tell a truly
        # unused branch from one that participates with zero per-row weight.
        ctx.set_materialize_grads(False)
        ctx.mark_non_differentiable(hits_base, hits_corrected)
        return nll_base, hits_base, nll_corrected, hits_corrected

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_nll_base, grad_hits_base, grad_nll_corrected,
                 grad_hits_corrected):
        del grad_hits_base, grad_hits_corrected
        (base_logits, delta, targets, row_max_base, log_total_base,
         row_max_corrected, log_total_corrected) = ctx.saved_tensors
        if grad_nll_base is None and grad_nll_corrected is None:
            return None, None, None, None, None
        active_base = grad_nll_base is not None
        active_corrected = grad_nll_corrected is not None
        rows, vocab = base_logits.shape
        if grad_nll_base is None:
            grad_nll_base = torch.zeros(rows, device=base_logits.device,
                                        dtype=torch.float32)
        if grad_nll_corrected is None:
            grad_nll_corrected = torch.zeros(rows, device=base_logits.device,
                                             dtype=torch.float32)
        suffix_start = ctx.suffix_start
        block_size = ctx.block_size
        suffix_len = block_size - suffix_start
        tiles = triton.cdiv(vocab, _BLOCK_N)
        dbase = torch.empty_like(base_logits)
        ddelta = torch.empty_like(delta)
        with torch.cuda.device(base_logits.device):
            _parts_dlogits[(rows, tiles)](
                base_logits,
                delta,
                row_max_base,
                log_total_base,
                row_max_corrected,
                log_total_corrected,
                targets,
                grad_nll_base.contiguous(),
                grad_nll_corrected.contiguous(),
                dbase,
                ddelta,
                vocab,
                int(active_base),
                int(active_corrected),
                tiles,
                _BLOCK_N,
                suffix_start,
                block_size,
                suffix_len,
                num_warps=_NUM_WARPS_N,
                enable_fp_fusion=False,
            )
        return dbase, ddelta, None, None, None


def parts_ce_from_logits(
    base_logits: torch.Tensor,
    delta: torch.Tensor,
    targets: torch.Tensor,
    *,
    suffix_start: int,
    block_size: int,
):
    """Per-row tiled CE for the backbone and ``base_logits + delta``.

    The corrected suffix is formed inside the kernel, so the full corrected
    logits tensor is never materialized. Returns
    ``(base_nll, base_hits, corrected_nll, corrected_hits)``. The NLL tensors
    are FP32 and differentiable; the hit tensors are FP32 ``{0, 1}`` and
    detached. The caller owns any mean/sum normalization and must use
    :func:`use_parts_ce` before calling this.
    """
    if _triton_unavailable():
        raise RuntimeError(
            "fused CE from logits requires Triton; use the PyTorch reference"
        ) from _TRITON_IMPORT_ERROR
    if not use_parts_ce(
        base_logits, delta, targets,
        suffix_start=suffix_start, block_size=block_size,
    ):
        raise ValueError("logits/delta do not satisfy the parts fused CE contract")
    if not targets.is_contiguous():
        targets = targets.contiguous()
    return _PartsCEFromLogits.apply(
        base_logits, delta, targets, suffix_start, block_size)
