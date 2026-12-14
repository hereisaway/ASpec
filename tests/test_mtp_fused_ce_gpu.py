# Copyright 2026 Ant Group Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""GPU parity for the fused MTP cross-entropy loss chunk.

Run with ``ASPEC_RUN_GPU_INTEGRATION=1`` on a CUDA device.  The reference is
PyTorch BF16 ``F.cross_entropy`` over the same features and frozen head.
"""

import os
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

if os.environ.get("ASPEC_RUN_GPU_INTEGRATION") != "1":
    pytest.skip("set ASPEC_RUN_GPU_INTEGRATION=1 for GPU integration", allow_module_level=True)
if not torch.cuda.is_available():
    pytest.skip("CUDA is required", allow_module_level=True)
pytest.importorskip("triton")

import aspec.models.mtp as mtp_module  # noqa: E402
from aspec.models.mtp import MTPModel  # noqa: E402
from aspec.models.ops.medusa_ce import use_fused_medusa_ce  # noqa: E402


class _Draft(nn.Module):
    def __init__(self, hidden=16, vocab=4097):
        super().__init__()
        self.config = SimpleNamespace(num_hidden_layers=1)
        self.lm_head = nn.Linear(hidden, vocab, bias=False)


def _wrapper():
    return MTPModel(_Draft(), length=1).to(device="cuda", dtype=torch.bfloat16)


def _assert_gradient_close(actual, expected, name):
    assert torch.isfinite(actual).all(), f"{name} has non-finite values"
    error = ((actual.float() - expected.float()).norm()
             / expected.float().norm().clamp_min(1e-6))
    assert error < 2e-2, f"{name} relative norm error {error.item():.4f}"


def test_mtp_loss_chunk_fused_matches_reference():
    torch.manual_seed(7)
    wrapper = _wrapper()
    weight = wrapper.draft_model.lm_head.weight
    features = torch.randn(128, 16, device="cuda", dtype=torch.bfloat16,
                           requires_grad=True)
    targets = torch.randint(0, weight.shape[0], (128,), device="cuda")
    assert use_fused_medusa_ce(features, weight, num_rows=128)

    ref_features = features.detach().clone().requires_grad_(True)
    ref_logits = wrapper.draft_model.lm_head(ref_features)
    ref_loss = F.cross_entropy(ref_logits.float(), targets, reduction="sum")
    ref_hits = (ref_logits.argmax(-1) == targets).float().sum()
    ref_loss.backward()

    loss, hits = wrapper._mtp_loss_chunk(features, targets)
    loss.backward()

    torch.testing.assert_close(loss, ref_loss, rtol=2e-2, atol=2e-3)
    torch.testing.assert_close(hits, ref_hits)
    _assert_gradient_close(features.grad, ref_features.grad, "fused features")


def test_mtp_loss_chunk_small_rows_use_reference(monkeypatch):
    wrapper = _wrapper()
    weight = wrapper.draft_model.lm_head.weight
    features = torch.randn(16, 16, device="cuda", dtype=torch.bfloat16,
                           requires_grad=True)
    targets = torch.randint(0, weight.shape[0], (16,), device="cuda")
    assert not use_fused_medusa_ce(features, weight, num_rows=16)

    def reject_fused(*args, **kwargs):
        raise AssertionError("small MTP chunks must not use the fused kernel")

    monkeypatch.setattr(mtp_module, "medusa_head_ce", reject_fused)
    loss, hits = wrapper._mtp_loss_chunk(features, targets)
    assert torch.isfinite(loss) and torch.isfinite(hits)
    loss.backward()
    assert torch.isfinite(features.grad).all()
