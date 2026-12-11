# Copyright 2026 Ant Group Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""CPU checks for fused absorbed-MLA tile selection and scale validation."""

import pytest
import torch

from aspec.models.ops import absorbed_mla_fused as fused_ops


def _select(candidates, estimate, limit, *, query_len=8, block_k=512, block_dr=64):
    return fused_ops._select_tile_sizes(
        candidates,
        estimate,
        block_k,
        block_dr,
        query_len,
        torch.device("cpu"),
        limit=limit,
    )


@pytest.mark.parametrize(
    "limit,query_len,expected",
    [
        (101376, 8, ((16, 64), (16, 32), (16, 32))),
        (101376, 64, ((32, 32), (16, 32), (32, 16))),
        (167936, 64, ((32, 64), (16, 64), (32, 32))),
        (232448, 64, ((32, 64), (16, 64), (64, 32))),
    ],
)
def test_tile_selection_fits_shared_memory(limit, query_len, expected):
    fwd = _select(
        fused_ops._FWD_CANDIDATES,
        fused_ops._fwd_shared_bytes,
        limit,
        query_len=query_len,
    )
    dq = _select(
        fused_ops._DQ_CANDIDATES,
        fused_ops._dq_shared_bytes,
        limit,
        query_len=query_len,
    )
    dkdv = _select(
        fused_ops._DKDV_CANDIDATES,
        fused_ops._dkdv_shared_bytes,
        limit,
        query_len=query_len,
    )
    assert (fwd, dq, dkdv) == expected
    assert fused_ops._fwd_shared_bytes(*fwd, 512, 64) <= limit
    assert fused_ops._dq_shared_bytes(*dq, 512, 64) <= limit
    assert fused_ops._dkdv_shared_bytes(*dkdv, 512, 64) <= limit


def test_tile_selection_rejects_too_little_shared_memory():
    with pytest.raises(RuntimeError, match="shared memory"):
        _select(
            fused_ops._FWD_CANDIDATES,
            fused_ops._fwd_shared_bytes,
            1024,
        )


def _make_core_tensors():
    return (
        torch.zeros(1, 2, 1, 4),
        torch.zeros(1, 2, 1, 2),
        torch.zeros(1, 3, 4),
        torch.zeros(1, 3, 2),
    )


@pytest.mark.parametrize(
    "softmax_scale",
    [0.0, -0.1, float("nan"), float("inf"), True],
)
def test_fused_core_rejects_invalid_softmax_scale(softmax_scale):
    with pytest.raises(ValueError, match="softmax_scale"):
        fused_ops.fused_absorbed_mla_core(
            *_make_core_tensors(), softmax_scale=softmax_scale
        )


@pytest.mark.parametrize(
    "softmax_scale",
    [0.0, -0.1, float("nan"), float("inf"), True],
)
def test_fused_attention_rejects_invalid_softmax_scale(softmax_scale):
    q_nope, q_rope, compressed_kv, k_rope = _make_core_tensors()
    with pytest.raises(ValueError, match="softmax_scale"):
        fused_ops.fused_absorbed_mla_attention(
            q_nope,
            q_rope,
            compressed_kv,
            k_rope,
            torch.zeros(7, 4),
            softmax_scale=softmax_scale,
        )


@pytest.mark.skipif(not fused_ops._HAS_TRITON, reason="triton is not installed")
def test_fused_core_rejects_cpu_tensors():
    tensor = torch.zeros(1, 2, 1, 16)
    with pytest.raises(RuntimeError, match="CUDA"):
        fused_ops.fused_absorbed_mla_core(
            tensor,
            tensor,
            torch.zeros(1, 2, 16),
            torch.zeros(1, 2, 16),
            softmax_scale=0.1,
        )
