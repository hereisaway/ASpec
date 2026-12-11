# Copyright 2026 Ant Group Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""GPU parity for DSpine's tiled full-vocabulary L1 path.

Run with ``ASPEC_RUN_GPU_INTEGRATION=1`` on a CUDA device.  The reference is
the PyTorch softmax L1 over the same BF16 logits.
"""

import os

import pytest
import torch

if os.environ.get("ASPEC_RUN_GPU_INTEGRATION") != "1":
    pytest.skip("set ASPEC_RUN_GPU_INTEGRATION=1 for GPU integration", allow_module_level=True)
if not torch.cuda.is_available():
    pytest.skip("CUDA is required", allow_module_level=True)
if torch.cuda.get_device_capability(0) != (9, 0):
    pytest.skip("tiled L1 parity requires an SM90 device", allow_module_level=True)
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
    return DSpineModel(
        draft,
        block_size=config.block_size,
        num_anchors=8,
        attention_backend="sdpa",
    )


def _make_inputs():
    generator = torch.Generator(device="cuda").manual_seed(17)
    return {
        "input_ids": torch.randint(
            1, 4096, (1, 32), device="cuda", generator=generator),
        "hidden_states_list": torch.randn(
            1, 32, 32, device="cuda", dtype=torch.bfloat16, generator=generator),
        "loss_mask": torch.ones(1, 32, device="cuda"),
        "lm_head_weight": torch.randn(
            4097, 32, device="cuda", dtype=torch.bfloat16, generator=generator),
        "last_hidden_states": torch.randn(
            1, 32, 32, device="cuda", dtype=torch.bfloat16, generator=generator),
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


def test_dspine_tiled_l1_matches_reference(monkeypatch):
    model = _make_model().to(device="cuda", dtype=torch.bfloat16)
    inputs = _make_inputs()
    model.train()
    real_use = dspine_module.use_sm90_tiled_l1

    monkeypatch.setattr(dspine_module, "use_sm90_tiled_l1", lambda *_: False)
    loss_ref, *_ = model(**inputs, global_step=0, total_steps=1)
    assert model.l1_loss_backend == "torch"
    loss_ref.backward()
    grads_ref = {
        name: param.grad.detach().clone()
        for name, param in model.named_parameters()
        if param.grad is not None
    }
    model.zero_grad(set_to_none=True)

    monkeypatch.setattr(dspine_module, "use_sm90_tiled_l1", real_use)
    loss_fused, *_ = model(**inputs, global_step=0, total_steps=1)
    assert model.l1_loss_backend == "tiled_fp32"
    loss_fused.backward()

    torch.testing.assert_close(loss_fused, loss_ref, rtol=2e-2, atol=2e-3)
    for name, param in model.named_parameters():
        if param.grad is None:
            assert name not in grads_ref
            continue
        assert name in grads_ref, name
        _assert_gradient_close(param.grad, grads_ref[name], name)


def test_dspine_tiled_l1_avoids_full_vocab_teacher_softmax(monkeypatch):
    model = _make_model().to(device="cuda", dtype=torch.bfloat16)
    inputs = _make_inputs()
    model.train()
    vocab = inputs["lm_head_weight"].shape[0]
    real_softmax = torch.softmax
    softmax_shapes = []

    def spy(value, *args, **kwargs):
        softmax_shapes.append(tuple(value.shape))
        return real_softmax(value, *args, **kwargs)

    monkeypatch.setattr(torch, "softmax", spy)
    loss, *_ = model(**inputs, global_step=0, total_steps=1)
    assert model.l1_loss_backend == "tiled_fp32"
    assert torch.isfinite(loss)
    full_vocab = [shape for shape in softmax_shapes if shape and shape[-1] == vocab]
    assert not full_vocab, f"full-vocabulary softmax materialized: {full_vocab}"


def test_tiled_l1_launches_on_tensor_device():
    if torch.cuda.device_count() < 2:
        pytest.skip("two GPUs are required for the non-current-device launch")
    from aspec.models.ops.tiled_l1 import tiled_l1_from_logits

    torch.cuda.set_device(0)
    device = torch.device("cuda:1")
    generator = torch.Generator(device=device).manual_seed(23)
    draft = torch.randn(64, 4097, device=device, dtype=torch.bfloat16,
                        generator=generator).requires_grad_(True)
    teacher = torch.randn(64, 4097, device=device, dtype=torch.bfloat16,
                          generator=generator)
    weights = torch.rand(64, device=device, generator=generator) + 0.5

    reference = (
        (torch.softmax(draft.float(), -1) - torch.softmax(teacher.float(), -1))
        .abs().sum(-1) * weights
    ).sum()
    reference.backward()
    expected_grad = draft.grad.detach().clone()

    draft_fused = draft.detach().clone().requires_grad_(True)
    fused = (tiled_l1_from_logits(draft_fused, teacher) * weights).sum()
    fused.backward()

    torch.testing.assert_close(fused, reference, rtol=2e-3, atol=2e-3)
    _assert_gradient_close(draft_fused.grad, expected_grad, "non-current-device draft")
