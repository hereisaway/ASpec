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

    model._reuse_context_teacher_projection = False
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
    model._reuse_context_teacher_projection = True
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


def test_indexed_teacher_preserves_batched_shortlists_and_gradients(monkeypatch):
    import aspec.models.ops.tiled_l1 as tiled

    torch.manual_seed(42)
    model = _make_model().to(device="cuda", dtype=torch.bfloat16).train()
    inputs = _make_inputs()
    for key in inputs.keys() - {"lm_head_weight"}:
        inputs[key] = torch.cat([inputs[key], inputs[key].clone()])
    inputs["last_hidden_states"][1].neg_()
    inputs["injected_keep_mask"][1, -2:] = False
    model.draft_model.initialize_transfer_space(inputs["lm_head_weight"])
    original = tiled.tiled_l1_from_logits
    seen = []

    def capture(logits, target, **kwargs):
        seen.append((
            target.shape,
            kwargs.get("target_indices"),
            kwargs.get("return_teacher_norm"),
        ))
        return original(logits, target, **kwargs)

    monkeypatch.setattr(tiled, "tiled_l1_from_logits", capture)
    indexed = model(**inputs)
    indexed[0].backward()
    grads = [p.grad.clone() for p in model.parameters() if p.grad is not None]
    model.zero_grad(set_to_none=True)
    shape, rows, teacher_norm = seen.pop()
    assert shape == (64, 4097)
    assert teacher_norm is True
    anchors = inputs["injected_anchors"] * inputs["injected_keep_mask"]
    expected = anchors[..., None] + torch.arange(7, device="cuda")
    expected[1] += 32
    torch.testing.assert_close(rows, expected.flatten())

    # Keep the same tiled epilogue, but force the original expanded teacher.
    model._reuse_context_teacher_projection = False
    expanded = model(**inputs)
    expanded[0].backward()
    assert seen == [((16, 7, 4097), None, True)]
    torch.testing.assert_close(indexed, expanded)
    for actual, expected in zip(
        (p.grad for p in model.parameters() if p.grad is not None), grads, strict=True
    ):
        _assert_gradient_close(actual, expected, "indexed teacher")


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


@pytest.mark.parametrize("high_candidates", [8, 9])
def test_tiled_teacher_mass_cutoff_matches_pytorch_refinement(high_candidates):
    from aspec.models.dspine import refinement_loss
    from aspec.models.ops.tiled_l1 import tiled_l1_from_logits

    torch.manual_seed(19)
    vocab = 151936
    teacher = torch.full((1, vocab), -64.0, device="cuda", dtype=torch.bfloat16)
    teacher[0, :80000] = 64.0
    draft = teacher.clone()
    _, teacher_norm = tiled_l1_from_logits(
        draft, teacher, return_teacher_norm=True)
    max_y, inv_y = teacher_norm.unbind(dim=-1)
    candidates = torch.cat((
        torch.arange(high_candidates, device="cuda"),
        torch.arange(80000, 80008, device="cuda"),
    )).unsqueeze(0)
    teacher_candidate_logits = teacher.gather(-1, candidates)
    tiled_candidates = (
        (teacher_candidate_logits.float() - max_y.unsqueeze(-1)).exp()
        * inv_y.unsqueeze(-1)
    )
    reference_candidates = torch.softmax(
        teacher.float(), dim=-1).gather(-1, candidates)
    threshold = 1e-4
    expected_eligible = high_candidates > 8
    assert bool((reference_candidates.sum(-1) > threshold).item()) is expected_eligible
    assert bool((tiled_candidates.sum(-1) > threshold).item()) is expected_eligible

    proposal_labels = candidates[:, 0]
    proposal_weights = torch.ones(1, device="cuda")
    proposal_supervised = torch.ones(1, device="cuda", dtype=torch.bool)
    kwargs = dict(
        candidates=candidates,
        teacher_candidate_logits=teacher_candidate_logits,
        proposal_labels=proposal_labels,
        proposal_weights=proposal_weights,
        proposal_supervised=proposal_supervised,
        ce_weight=0.5,
        mass_threshold=threshold,
    )
    reference_scores = torch.randn(
        1, candidates.shape[1], device="cuda", dtype=torch.float32,
        requires_grad=True)
    reference = refinement_loss(
        scores=reference_scores,
        target_candidates=reference_candidates,
        **kwargs,
    )
    reference_grad = torch.autograd.grad(reference[0], reference_scores)[0]
    tiled_scores = reference_scores.detach().clone().requires_grad_(True)
    tiled = refinement_loss(
        scores=tiled_scores,
        target_candidates=tiled_candidates,
        **kwargs,
    )
    tiled_grad = torch.autograd.grad(tiled[0], tiled_scores)[0]
    assert reference[4].item() == float(expected_eligible)
    torch.testing.assert_close(tiled[4], reference[4], rtol=0, atol=0)
    torch.testing.assert_close(tiled[0], reference[0], rtol=1e-6, atol=1e-8)
    torch.testing.assert_close(tiled_grad, reference_grad, rtol=1e-5, atol=1e-6)
