# Copyright 2026 Ant Group Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""GPU parity for DSpine's fused from-logits CE epilogue.

Run with ``ASPEC_RUN_GPU_INTEGRATION=1`` on a CUDA device. The reference is
the PyTorch cross-entropy over the same BF16 logits.
"""

import os

import pytest
import torch

if os.environ.get("ASPEC_RUN_GPU_INTEGRATION") != "1":
    pytest.skip("set ASPEC_RUN_GPU_INTEGRATION=1 for GPU integration", allow_module_level=True)
if not torch.cuda.is_available():
    pytest.skip("CUDA is required", allow_module_level=True)
if torch.cuda.get_device_capability(0) < (8, 0):
    pytest.skip("fused CE requires compute capability >= 8.0", allow_module_level=True)
pytest.importorskip("triton")

import aspec.models.dspine as dspine_module  # noqa: E402
from aspec.models.draft.dspine import DSpineConfig, DSpineDraftModel  # noqa: E402
from aspec.models.dspine import DSpineModel  # noqa: E402


def _make_model():
    config = DSpineConfig(
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=16,
        vocab_size=4097,
        num_target_layers=1,
        target_hidden_size=32,
        target_num_hidden_layers=4,
        target_layer_ids=[1],
        mask_token_id=4096,
        max_position_embeddings=128,
        block_size=16,
        dspine_config={
            "transfer_rank": 8,
            "message_size": 8,
            "top_k": 4,
            "alignment_warmup_steps": 0,
            "replacement_layers": 1,
            "replacement_probability": 0.0,
        },
    )
    draft = DSpineDraftModel(config)
    draft.freeze_embedding()
    return DSpineModel(
        draft,
        block_size=config.block_size,
        num_anchors=8,
        attention_backend="sdpa",
    )


def _make_inputs():
    generator = torch.Generator(device="cuda").manual_seed(23)
    return {
        "input_ids": torch.randint(
            1, 4096, (1, 64), device="cuda", generator=generator),
        "hidden_states_list": torch.randn(
            1, 64, 32, device="cuda", dtype=torch.bfloat16, generator=generator),
        "loss_mask": torch.ones(1, 64, device="cuda"),
        "lm_head_weight": torch.randn(
            4097, 32, device="cuda", dtype=torch.bfloat16, generator=generator),
        "last_hidden_states": torch.randn(
            1, 64, 32, device="cuda", dtype=torch.bfloat16, generator=generator),
        "injected_anchors": torch.tensor(
            [[2, 5, 8, 11, 14, 17, 20, 23]], device="cuda"),
        "injected_keep_mask": torch.ones(
            1, 8, dtype=torch.bool, device="cuda"),
    }


def _assert_gradient_close(actual, expected, name):
    assert torch.isfinite(actual).all(), f"{name} has non-finite values"
    error = ((actual.float() - expected.float()).norm()
             / expected.float().norm().clamp_min(1e-6))
    assert error < 2e-2, f"{name} relative norm error {error.item():.4f}"


def test_dspine_fused_ce_matches_reference(monkeypatch):
    model = _make_model().to(device="cuda", dtype=torch.bfloat16).train()
    inputs = _make_inputs()
    real_use = dspine_module.use_fused_ce
    real_ce = dspine_module.ce_from_logits

    monkeypatch.setattr(dspine_module, "use_fused_ce", lambda *args, **kwargs: False)
    loss_ref, acc_ref, loss_pp_ref, acc_pp_ref, count_pp_ref, comp_ref, _ = model(
        **inputs, global_step=0, total_steps=1)
    assert model.ce_loss_backend == "torch"
    loss_ref.backward()
    grads_ref = {
        name: param.grad.detach().clone()
        for name, param in model.named_parameters()
        if param.grad is not None
    }
    model.zero_grad(set_to_none=True)

    calls = []

    def counted_ce(flat_logits, flat_targets):
        calls.append((tuple(flat_logits.shape), tuple(flat_targets.shape)))
        return real_ce(flat_logits, flat_targets)

    monkeypatch.setattr(dspine_module, "use_fused_ce", real_use)
    monkeypatch.setattr(dspine_module, "ce_from_logits", counted_ce)
    loss_fused, acc_fused, loss_pp_fused, acc_pp_fused, count_pp_fused, comp_fused, _ = model(
        **inputs, global_step=0, total_steps=1)
    assert model.ce_loss_backend == "tiled_fp32"
    assert calls == [((120, 4097), (120,))]
    loss_fused.backward()

    torch.testing.assert_close(loss_fused, loss_ref, rtol=2e-2, atol=2e-3)
    torch.testing.assert_close(acc_fused, acc_ref, rtol=0, atol=1e-6)
    torch.testing.assert_close(loss_pp_fused, loss_pp_ref, rtol=2e-2, atol=2e-3)
    torch.testing.assert_close(acc_pp_fused, acc_pp_ref, rtol=0, atol=1e-6)
    assert torch.equal(count_pp_fused, count_pp_ref)
    torch.testing.assert_close(
        comp_fused["dspine/backbone_acc"][0],
        comp_ref["dspine/backbone_acc"][0],
        rtol=0, atol=1e-6,
    )
    assert comp_fused["dspine/backbone_acc"][1] == comp_ref["dspine/backbone_acc"][1]
    for name, param in model.named_parameters():
        if param.grad is None:
            assert name not in grads_ref
            continue
        assert name in grads_ref, name
        _assert_gradient_close(param.grad, grads_ref[name], name)


def test_dspine_alignment_prepass_uses_fused_ce(monkeypatch):
    model = _make_model().to(device="cuda", dtype=torch.bfloat16)
    inputs = _make_inputs()
    model.draft_model.initialize_transfer_space(inputs["lm_head_weight"])
    calls = []
    real_ce = dspine_module.ce_from_logits

    def counted_ce(flat_logits, flat_targets):
        calls.append((tuple(flat_logits.shape), tuple(flat_targets.shape)))
        return real_ce(flat_logits, flat_targets)

    monkeypatch.setattr(dspine_module, "ce_from_logits", counted_ce)
    with torch.no_grad():
        pair = model(
            **inputs, global_step=0, total_steps=1, alignment_prepass=True)
        full = model(**inputs, global_step=0, total_steps=1)
    assert model.ce_loss_backend == "tiled_fp32"
    assert calls == [((120, 4097), (120,)), ((120, 4097), (120,))]
    backbone_ce = full[5]["dspine/backbone_ce"]
    torch.testing.assert_close(pair[0], backbone_ce[0], rtol=0, atol=0)
    torch.testing.assert_close(pair[1], backbone_ce[1], rtol=0, atol=0)


def test_dspine_ce_falls_back_for_small_selection(monkeypatch):
    config = DSpineConfig(
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=16,
        vocab_size=4097,
        num_target_layers=1,
        target_hidden_size=32,
        target_num_hidden_layers=4,
        target_layer_ids=[1],
        mask_token_id=4096,
        max_position_embeddings=128,
        block_size=8,
        dspine_config={
            "transfer_rank": 8,
            "message_size": 8,
            "top_k": 4,
            "alignment_warmup_steps": 0,
            "replacement_layers": 1,
            "replacement_probability": 0.0,
        },
    )
    draft = DSpineDraftModel(config)
    draft.freeze_embedding()
    model = DSpineModel(
        draft, block_size=config.block_size, num_anchors=8,
        attention_backend="sdpa",
    ).to(device="cuda", dtype=torch.bfloat16).train()
    inputs = {
        "input_ids": torch.randint(1, 4096, (1, 32), device="cuda"),
        "hidden_states_list": torch.randn(
            1, 32, 32, device="cuda", dtype=torch.bfloat16),
        "loss_mask": torch.ones(1, 32, device="cuda"),
        "lm_head_weight": torch.randn(
            4097, 32, device="cuda", dtype=torch.bfloat16),
        "last_hidden_states": torch.randn(
            1, 32, 32, device="cuda", dtype=torch.bfloat16),
        "injected_anchors": torch.tensor(
            [[2, 5, 8, 11, 14, 17, 20, 23]], device="cuda"),
        "injected_keep_mask": torch.ones(1, 8, dtype=torch.bool, device="cuda"),
    }

    def reject_fused(*args, **kwargs):
        raise AssertionError("small DSpine selection must use torch CE")

    monkeypatch.setattr(dspine_module, "ce_from_logits", reject_fused)
    loss, *_ = model(**inputs, global_step=0, total_steps=1)
    assert model.ce_loss_backend == "torch"
    assert torch.isfinite(loss)
    loss.backward()
