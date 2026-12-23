# Copyright 2026 Ant Group Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""CPU fallback and selection-chunking tests for native MTP CE."""

from types import SimpleNamespace

import torch
from torch import nn

import aspec.models.mtp as mtp_module
from aspec.models.mtp import MTPModel


class _Draft(nn.Module):
    def __init__(self, hidden=16, vocab=13):
        super().__init__()
        self.config = SimpleNamespace(num_hidden_layers=1)
        self.lm_head = nn.Linear(hidden, vocab, bias=False)
        self.scale = nn.Parameter(torch.ones(1))

    def predict(self, state, ids, positions, layout, *, depth):
        return state * self.scale


def _wrapper():
    return MTPModel(_Draft(), length=1)


def test_save_fused_logits_budget_uses_actual_checkpointing_state(monkeypatch):
    calls = []

    def record(tokens, vocab, num_heads, checkpointed):
        calls.append((tokens, vocab, num_heads, checkpointed))
        return False

    monkeypatch.setattr(mtp_module, "should_save_fused_logits", record)
    wrapper = _wrapper()
    assert wrapper._save_fused_logits(300, 17) is False
    assert calls[-1] == (300, 17, 1, True)
    with torch.no_grad():
        assert wrapper._save_fused_logits(300, 17) is False
        assert calls[-1] == (300, 17, 1, False)
    wrapper.eval()
    assert wrapper._save_fused_logits(300, 17) is False
    assert calls[-1] == (300, 17, 1, False)


def test_selected_loss_uses_one_fused_call_for_all_rows(monkeypatch):
    wrapper = _wrapper()
    features = torch.randn(300, 16)
    targets = torch.randint(0, 13, (300,))
    calls = []

    def fake_medusa(hidden, weight, target, **kwargs):
        calls.append((hidden.shape, kwargs))
        return hidden.float().sum(-1), torch.zeros(hidden.shape[0])

    monkeypatch.setattr(mtp_module, "use_fused_medusa_ce", lambda *args, **kwargs: True)
    monkeypatch.setattr(mtp_module, "medusa_head_ce", fake_medusa)
    loss, hits = wrapper._mtp_selected_loss(features, targets)
    assert calls == [((300, 16), {"save_logits": True})]
    torch.testing.assert_close(loss, features.float().sum())
    torch.testing.assert_close(hits, torch.zeros(()))


def test_selected_loss_reference_fallback_chunks_large_selections(monkeypatch):
    wrapper = _wrapper()
    features = torch.randn(300, 16, requires_grad=True)
    targets = torch.randint(0, 13, (300,))
    chunks = []
    reference = wrapper._reference_mtp_loss_chunk

    def spy(chunk_features, chunk_targets):
        chunks.append(chunk_features.shape[0])
        return reference(chunk_features, chunk_targets)

    def reject_fused(*args, **kwargs):
        raise AssertionError("fused CE must not run for ineligible CPU inputs")

    monkeypatch.setattr(wrapper, "_reference_mtp_loss_chunk", spy)
    monkeypatch.setattr(mtp_module, "use_fused_medusa_ce", lambda *args, **kwargs: False)
    monkeypatch.setattr(mtp_module, "medusa_head_ce", reject_fused)
    loss, hits = wrapper._mtp_selected_loss(features, targets)
    assert chunks == [128, 128, 44]
    loss.backward()
    assert torch.isfinite(loss) and torch.isfinite(hits)
    assert torch.isfinite(features.grad).all()


def test_selected_loss_fallback_checkpoints_each_128_chunk(monkeypatch):
    wrapper = _wrapper().train()
    features = torch.randn(300, 16, requires_grad=True)
    targets = torch.randint(0, 13, (300,))
    real_checkpoint = mtp_module.checkpoint
    chunks = []

    def recording(fn, *args, **kwargs):
        chunks.append(args[0].shape[0])
        return real_checkpoint(fn, *args, **kwargs)

    monkeypatch.setattr(mtp_module, "checkpoint", recording)
    loss, hits = wrapper._mtp_selected_loss(features, targets)
    assert chunks == [128, 128, 44]
    loss.backward()
    assert len(chunks) >= 3 and all(size <= 128 for size in chunks)


def test_selected_loss_small_selection_uses_reference(monkeypatch):
    wrapper = _wrapper()
    features = torch.randn(32, 16, requires_grad=True)
    targets = torch.randint(0, 13, (32,))

    def reject_fused(*args, **kwargs):
        raise AssertionError("small selections must use the reference path")

    monkeypatch.setattr(mtp_module, "medusa_head_ce", reject_fused)
    loss, hits = wrapper._mtp_selected_loss(features, targets)
    loss.backward()
    assert torch.isfinite(loss) and torch.isfinite(hits)
    assert torch.isfinite(features.grad).all()


def test_forward_supervises_long_padded_selection_in_one_call(monkeypatch):
    wrapper = _wrapper().train()
    ids = torch.randint(0, 13, (1, 260))
    hidden = torch.randn(1, 260, 16)
    mask = torch.ones(1, 260)
    attention = torch.ones(1, 260)
    seen = []
    selected_loss = wrapper._mtp_selected_loss

    def spy(features, targets, logits_budget=None):
        seen.append((features.shape[0], targets.shape[0]))
        return selected_loss(features, targets, logits_budget)

    monkeypatch.setattr(wrapper, "_mtp_selected_loss", spy)
    losses, *_ = wrapper(ids, hidden, mask, attention)
    assert seen == [(258, 258)]
    sum(losses).backward()
    assert seen and all(shape == (258, 258) for shape in seen)
    assert torch.isfinite(wrapper.draft_model.scale.grad).all()


def test_fused_selected_loss_does_not_wrap_outer_checkpoint(monkeypatch):
    wrapper = _wrapper().train()
    features = torch.randn(300, 16, requires_grad=True)
    targets = torch.randint(0, 13, (300,))
    calls = []

    def fake_medusa(hidden, weight, target, **kwargs):
        calls.append((hidden.shape[0], kwargs))
        return hidden.float().sum(-1), torch.zeros(hidden.shape[0])

    def reject_checkpoint(*args, **kwargs):
        raise AssertionError("fused selected loss must not use outer checkpoint")

    monkeypatch.setattr(mtp_module, "use_fused_medusa_ce", lambda *a, **k: True)
    monkeypatch.setattr(mtp_module, "medusa_head_ce", fake_medusa)
    monkeypatch.setattr(mtp_module, "checkpoint", reject_checkpoint)
    loss, hits = wrapper._mtp_selected_loss(features, targets)
    assert calls == [(300, {"save_logits": True})]
    loss.backward()
    assert torch.isfinite(features.grad).all()
    assert torch.isfinite(hits)


def test_forward_padded_metrics_stay_fp32_for_empty_and_nonempty_bf16_mask():
    wrapper = _wrapper().train().to(dtype=torch.bfloat16)
    ids = torch.randint(0, 13, (1, 8))
    hidden = torch.randn(1, 8, 16, dtype=torch.bfloat16)
    attention = torch.ones(1, 8)

    for mask in (torch.zeros(1, 8), torch.ones(1, 8)):
        wrapper.zero_grad(set_to_none=True)
        losses, detached, accs, counts, alphas = wrapper(
            ids, hidden, mask, attention)
        for tensor in (*losses, *detached, *accs, *counts, *alphas):
            assert tensor.dtype == torch.float32
        sum(losses).backward()
        assert wrapper.draft_model.scale.grad is not None
        assert torch.isfinite(wrapper.draft_model.scale.grad).all()


def test_save_fused_logits_shares_budget_across_calls(monkeypatch):
    monkeypatch.setattr(mtp_module, "SAVE_LOGITS_BUDGET_BYTES", 500)
    wrapper = _wrapper().train()
    budget = wrapper._fused_logits_budget()
    assert budget == [500]
    assert wrapper._save_fused_logits(10, 13, budget) is True
    assert budget == [240]
    assert wrapper._save_fused_logits(10, 13, budget) is False
    assert budget == [240]
    assert wrapper._save_fused_logits(5, 13, budget) is True
    assert budget == [110]


def test_forward_shares_logits_budget_across_depths_and_samples(monkeypatch):
    monkeypatch.setattr(mtp_module, "SAVE_LOGITS_BUDGET_BYTES", 200)
    wrapper = MTPModel(_Draft(), length=3).train()
    ids = torch.randint(0, 13, (2, 10))
    hidden = torch.randn(2, 10, 16)
    mask = torch.ones(2, 10)
    attention = torch.ones(2, 10)
    saved = []

    def fake_medusa(features, weight, targets, **kwargs):
        saved.append(kwargs["save_logits"])
        return features.float().sum(-1), torch.zeros(features.shape[0])

    monkeypatch.setattr(mtp_module, "use_fused_medusa_ce", lambda *a, **k: True)
    monkeypatch.setattr(mtp_module, "medusa_head_ce", fake_medusa)
    for _ in range(2):
        saved.clear()
        wrapper.zero_grad(set_to_none=True)
        losses, *_ = wrapper(ids, hidden, mask, attention)
        assert saved == [True, False, False, False, False, False]
        sum(losses).backward()
        assert torch.isfinite(wrapper.draft_model.scale.grad).all()
