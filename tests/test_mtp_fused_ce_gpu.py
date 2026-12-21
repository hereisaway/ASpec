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
        self.scale = nn.Parameter(torch.ones(1))

    def predict(self, state, ids, positions, layout, *, depth):
        return state * self.scale


def _wrapper():
    return MTPModel(_Draft(), length=1).to(device="cuda", dtype=torch.bfloat16)


def _assert_gradient_close(actual, expected, name):
    assert torch.isfinite(actual).all(), f"{name} has non-finite values"
    error = ((actual.float() - expected.float()).norm()
             / expected.float().norm().clamp_min(1e-6))
    assert error < 2e-2, f"{name} relative norm error {error.item():.4f}"


def _skip_below_fused_capability():
    if torch.cuda.get_device_capability() < (8, 0):
        pytest.skip("fused Medusa CE requires compute capability >= 8.0")


def test_mtp_loss_chunk_fused_matches_reference():
    _skip_below_fused_capability()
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


@pytest.mark.parametrize("save_logits", [True, False])
def test_mtp_selected_loss_uses_single_fused_call(monkeypatch, save_logits):
    _skip_below_fused_capability()
    torch.manual_seed(11)
    wrapper = _wrapper()
    weight = wrapper.draft_model.lm_head.weight
    weight.requires_grad_(False)
    features = torch.randn(300, 16, device="cuda", dtype=torch.bfloat16,
                           requires_grad=True)
    targets = torch.randint(0, weight.shape[0], (300,), device="cuda")
    calls = []
    real_medusa = mtp_module.medusa_head_ce

    def counted_medusa(hidden, head_weight, hidden_targets, **kwargs):
        calls.append((hidden.shape[0], kwargs.copy()))
        return real_medusa(hidden, head_weight, hidden_targets, **kwargs)

    monkeypatch.setattr(wrapper, "_save_fused_logits", lambda *_: save_logits)
    monkeypatch.setattr(mtp_module, "medusa_head_ce", counted_medusa)
    loss, hits = wrapper._mtp_selected_loss(features, targets)
    assert len(calls) == 1 and calls[0] == (300, {"save_logits": save_logits})

    ref_features = features.detach().clone().requires_grad_(True)
    ref_loss = features.new_zeros((), dtype=torch.float32)
    ref_hits = features.new_zeros((), dtype=torch.float32)
    for start in range(0, 300, 128):
        chunk_loss, chunk_hits = wrapper._reference_mtp_loss_chunk(
            ref_features[start:start + 128], targets[start:start + 128])
        ref_loss = ref_loss + chunk_loss
        ref_hits = ref_hits + chunk_hits
    loss.backward()
    ref_loss.backward()
    torch.testing.assert_close(loss, ref_loss, rtol=2e-2, atol=2e-3)
    torch.testing.assert_close(hits, ref_hits)
    _assert_gradient_close(features.grad, ref_features.grad,
                           "selected fused features")


def test_mtp_selected_loss_small_rows_use_reference(monkeypatch):
    wrapper = _wrapper()
    weight = wrapper.draft_model.lm_head.weight
    features = torch.randn(40, 16, device="cuda", dtype=torch.bfloat16,
                           requires_grad=True)
    targets = torch.randint(0, weight.shape[0], (40,), device="cuda")
    assert not use_fused_medusa_ce(features, weight, num_rows=40)

    def reject_fused(*args, **kwargs):
        raise AssertionError("small MTP selections must not use the fused kernel")

    monkeypatch.setattr(mtp_module, "medusa_head_ce", reject_fused)
    loss, hits = wrapper._mtp_selected_loss(features, targets)
    ref_features = features.detach().clone().requires_grad_(True)
    ref_loss, ref_hits = wrapper._reference_mtp_loss_chunk(ref_features, targets)
    loss.backward()
    ref_loss.backward()
    torch.testing.assert_close(loss, ref_loss, rtol=0, atol=0)
    torch.testing.assert_close(hits, ref_hits)
    _assert_gradient_close(features.grad, ref_features.grad,
                           "small selection reference")


def _integration_setup(seed=3, n=300):
    torch.manual_seed(seed)
    draft = _Draft()
    draft.lm_head.weight.requires_grad_(False)
    wrapper = MTPModel(draft, length=1).to(device="cuda", dtype=torch.bfloat16)
    ids = torch.randint(0, 32, (1, n), device="cuda")
    hidden = torch.randn(1, n, 16, device="cuda", dtype=torch.bfloat16)
    mask = torch.ones(1, n, device="cuda", dtype=torch.bool)
    attn = torch.ones(1, n, device="cuda")
    positions = torch.arange(n, device="cuda")
    from aspec.models.ops.eagle_thd import EagleTHDLayout
    layout = EagleTHDLayout([n], ids.flatten(), mask.flatten(), positions)
    return wrapper, ids, hidden, mask, attn, layout


def _run_integration(wrapper, ids, hidden, mask, attn, layout, thd):
    if thd:
        out = wrapper(None, hidden, None, None, thd_layout=layout)
    else:
        out = wrapper(ids, hidden, mask, attn)
    losses, _, accs, counts, _ = out
    total = sum(losses)
    total.backward()
    grad = wrapper.draft_model.scale.grad.detach().clone()
    return total.detach(), accs[0].detach(), counts[0], grad


@pytest.mark.parametrize("thd", [False, True])
def test_mtp_integration_matches_reference_with_frozen_head(monkeypatch, thd):
    _skip_below_fused_capability()
    wrapper, ids, hidden, mask, attn, layout = _integration_setup()
    real_use = mtp_module.use_fused_medusa_ce
    real_medusa = mtp_module.medusa_head_ce
    calls = []

    def counted_medusa(*args, **kwargs):
        calls.append(args[0].shape[0])
        return real_medusa(*args, **kwargs)

    monkeypatch.setattr(mtp_module, "use_fused_medusa_ce", lambda *a, **k: False)
    ref = _run_integration(wrapper, ids, hidden, mask, attn, layout, thd)
    assert not calls

    wrapper.zero_grad(set_to_none=True)
    monkeypatch.setattr(mtp_module, "use_fused_medusa_ce", real_use)
    monkeypatch.setattr(mtp_module, "medusa_head_ce", counted_medusa)
    fused = _run_integration(wrapper, ids, hidden, mask, attn, layout, thd)

    assert calls, "the integration run must exercise the fused CE path"
    assert all(rows == 298 for rows in calls), calls
    torch.testing.assert_close(fused[0], ref[0], rtol=2e-2, atol=2e-3)
    torch.testing.assert_close(fused[1], ref[1])
    assert fused[2] == ref[2]
    _assert_gradient_close(fused[3], ref[3], "integration scale")


def _multi_depth_setup(seed=5, n=300, length=3):
    torch.manual_seed(seed)
    draft = _Draft()
    draft.lm_head.weight.requires_grad_(False)
    wrapper = MTPModel(draft, length=length).to(
        device="cuda", dtype=torch.bfloat16)
    ids = torch.randint(0, 32, (1, n), device="cuda")
    hidden = torch.randn(1, n, 16, device="cuda", dtype=torch.bfloat16)
    mask = torch.ones(1, n, device="cuda", dtype=torch.bool)
    attn = torch.ones(1, n, device="cuda")
    positions = torch.arange(n, device="cuda")
    from aspec.models.ops.eagle_thd import EagleTHDLayout
    layout = EagleTHDLayout([n], ids.flatten(), mask.flatten(), positions)
    return wrapper, ids, hidden, mask, attn, layout


@pytest.mark.parametrize("thd", [False, True])
def test_mtp_multi_depth_fused_batches_all_depths_once(monkeypatch, thd):
    _skip_below_fused_capability()
    wrapper, ids, hidden, mask, attn, layout = _multi_depth_setup()
    real_use = mtp_module.use_fused_medusa_ce
    real_medusa = mtp_module.medusa_head_ce
    calls = []

    def counted_medusa(*args, **kwargs):
        calls.append(args[0].shape[0])
        return real_medusa(*args, **kwargs)

    def run():
        wrapper.zero_grad(set_to_none=True)
        if thd:
            out = wrapper(None, hidden, None, None, thd_layout=layout)
        else:
            out = wrapper(ids, hidden, mask, attn)
        losses, _, accs, counts, _ = out
        sum(losses).backward()
        grad = wrapper.draft_model.scale.grad.detach().clone()
        return (
            [value.detach().clone() for value in losses],
            [value.detach().clone() for value in accs],
            [value.detach().clone() for value in counts],
            grad,
        )

    monkeypatch.setattr(mtp_module, "use_fused_medusa_ce", lambda *a, **k: False)
    reference = run()
    assert not calls

    monkeypatch.setattr(mtp_module, "use_fused_medusa_ce", real_use)
    monkeypatch.setattr(mtp_module, "medusa_head_ce", counted_medusa)
    fused = run()

    assert calls == [888]
    for actual, expected in zip(fused[0], reference[0], strict=True):
        torch.testing.assert_close(actual, expected, rtol=2e-2, atol=2e-3)
    for actual, expected in zip(fused[1], reference[1], strict=True):
        torch.testing.assert_close(actual, expected)
    for actual, expected in zip(fused[2], reference[2], strict=True):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    _assert_gradient_close(fused[3], reference[3], "multi-depth scale")
