# Copyright 2026 Ant Group Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""GPU parity and edge cases for the tiled JetSpec forward-KL epilogue.

Run with ``ASPEC_RUN_GPU_INTEGRATION=1`` on a CUDA device.  The reference is
the PyTorch chunked objective: BF16 logits cast to FP32, ``log_softmax`` and
``kl_div(log_target=True)``, scaled by ``T^2``.
"""

import os

import pytest
import torch
import torch.nn.functional as F

if os.environ.get("ASPEC_RUN_GPU_INTEGRATION") != "1":
    pytest.skip("set ASPEC_RUN_GPU_INTEGRATION=1 for GPU integration", allow_module_level=True)
if not torch.cuda.is_available():
    pytest.skip("CUDA is required", allow_module_level=True)
pytest.importorskip("triton")

from aspec.models.jetspec import (  # noqa: E402
    _ChunkedForwardKL,
    _projection_dtype,
)
from aspec.models.ops.jetspec_kl import (  # noqa: E402
    tiled_forward_kl_from_logits,
    use_fused_jetspec_kl,
)


def _logits(rows, vocab, seed=0, scale=1.0):
    generator = torch.Generator(device="cuda").manual_seed(seed)
    return torch.randn(rows, vocab, device="cuda", dtype=torch.bfloat16,
                       generator=generator) * scale


def _reference(draft, target, temperature, weights=None):
    log_q = F.log_softmax(draft.float() / temperature, dim=-1)
    log_p = F.log_softmax(target.float() / temperature, dim=-1)
    kl = F.kl_div(log_q, log_p, reduction="none", log_target=True).sum(-1)
    kl = kl * (temperature * temperature)
    if weights is None:
        return kl
    draft_ref = draft.detach().clone().requires_grad_(True)
    log_q = F.log_softmax(draft_ref.float() / temperature, dim=-1)
    log_p = F.log_softmax(target.float() / temperature, dim=-1)
    loss = (F.kl_div(log_q, log_p, reduction="none", log_target=True).sum(-1)
            * (temperature * temperature) * weights)
    loss.sum().backward()
    return kl, draft_ref.grad


def _weights(rows, seed=99):
    generator = torch.Generator(device="cuda").manual_seed(seed)
    return torch.rand(rows, device="cuda", dtype=torch.float32, generator=generator) + 0.5


def _assert_gradient_close(actual, expected, name):
    assert torch.isfinite(actual).all(), f"{name} has non-finite values"
    error = ((actual.float() - expected.float()).norm()
             / expected.float().norm().clamp_min(1e-6))
    assert error < 1e-2, f"{name} relative norm error {error.item():.4f}"
    max_abs = (actual.float() - expected.float()).abs().max()
    # Scale by the largest expected element; a 1.0 floor made the tolerance
    # larger than every element once the vocabulary was large. About two BF16
    # ulps (2^-7 each) cover the kernel's single BF16 rounding of that element.
    scale = expected.float().abs().max().clamp_min(1e-8)
    assert max_abs <= 2e-2 * scale, (
        f"{name} max abs error {max_abs.item():.6f} exceeds 2% of scale "
        f"{scale.item():.6f}"
    )


@pytest.mark.parametrize("vocab,rows", [(3, 1), (127, 7), (4097, 5), (16385, 3)])
@pytest.mark.parametrize("temperature", [0.5, 1.0, 2.0])
def test_tiled_kl_matches_reference(vocab, rows, temperature):
    draft = _logits(rows, vocab, seed=vocab + rows).detach().requires_grad_(True)
    target = _logits(rows, vocab, seed=7 * vocab + rows)
    weights = _weights(rows)
    actual = tiled_forward_kl_from_logits(draft, target, temperature)
    expected, expected_grad = _reference(
        draft.detach(), target, temperature, weights
    )
    torch.testing.assert_close(actual, expected, rtol=2e-3, atol=2e-3)
    (actual * weights).sum().backward()
    _assert_gradient_close(draft.grad, expected_grad, "draft")


def test_tiled_kl_large_logits_are_finite():
    draft = _logits(6, 4097, seed=1, scale=100.0).detach().requires_grad_(True)
    target = _logits(6, 4097, seed=2, scale=100.0)
    actual = tiled_forward_kl_from_logits(draft, target, 1.0)
    expected = _reference(draft.detach(), target, 1.0)
    assert torch.isfinite(actual).all()
    torch.testing.assert_close(actual, expected, rtol=5e-3, atol=5e-2)
    actual.sum().backward()
    assert torch.isfinite(draft.grad).all()


def test_tiled_kl_propagates_nan_teacher_row():
    draft = _logits(2, 4097, seed=3).detach().requires_grad_(True)
    target = _logits(2, 4097, seed=4)
    target[0, 17] = float("nan")
    actual = tiled_forward_kl_from_logits(draft, target, 1.0)
    expected = _reference(draft.detach(), target, 1.0)
    assert torch.isnan(actual[0])
    torch.testing.assert_close(actual[1], expected[1], rtol=2e-3, atol=2e-3)
    actual.sum().backward()
    # Triton's max ignores NaN, so only the NaN column of that row must be NaN;
    # the contract is that a bad row never looks finite, not that every column
    # of it is NaN.
    assert torch.isnan(draft.grad[0]).any()
    assert torch.isfinite(draft.grad[1]).all()


def test_tiled_kl_propagates_all_negative_inf_teacher_row():
    draft = _logits(2, 127, seed=5).detach().requires_grad_(True)
    target = _logits(2, 127, seed=6)
    target[0] = float("-inf")
    actual = tiled_forward_kl_from_logits(draft, target, 1.0)
    expected = _reference(draft.detach(), target, 1.0)
    assert torch.isnan(actual[0]) and torch.isnan(expected[0])
    torch.testing.assert_close(actual[1], expected[1], rtol=2e-3, atol=2e-3)
    actual.sum().backward()
    assert torch.isnan(draft.grad[0]).any()
    assert torch.isfinite(draft.grad[1]).all()


def test_tiled_kl_fails_closed():
    draft = _logits(2, 127)
    target = _logits(2, 127)
    with pytest.raises(ValueError):
        tiled_forward_kl_from_logits(draft.float(), target.float(), 1.0)
    with pytest.raises(ValueError):
        tiled_forward_kl_from_logits(draft.t(), target.t(), 1.0)
    with pytest.raises(ValueError):
        tiled_forward_kl_from_logits(draft, target.clone().requires_grad_(True), 1.0)
    with pytest.raises(ValueError):
        tiled_forward_kl_from_logits(draft.cpu(), target.cpu(), 1.0)
    with pytest.raises(ValueError):
        tiled_forward_kl_from_logits(draft, target, 0.0)


def _projection_inputs(rows, active_rows, hidden, vocab, seed=0, device="cuda"):
    device = torch.device(device)
    generator = torch.Generator(device=device).manual_seed(seed)
    hidden_states = torch.randn(rows, hidden, device=device, dtype=torch.bfloat16,
                                generator=generator)
    weight = torch.randn(vocab, hidden, device=device, dtype=torch.bfloat16,
                         generator=generator)
    draft = torch.randn(rows, vocab, device=device, dtype=torch.bfloat16,
                        generator=generator)
    active = torch.arange(active_rows, device=device)
    return hidden_states, weight, draft, active


def _chunked(hidden_states, weight, base, active, *, retain, fused,
             temperature=1.3, chunk_rows=4):
    draft = base.detach().clone().requires_grad_(True)
    loss = _ChunkedForwardKL.apply(
        draft, hidden_states, weight, temperature, chunk_rows, active,
        retain, fused,
    )
    loss.sum().backward()
    return loss.detach(), draft.grad


@pytest.mark.parametrize("retain,fused", [(False, True), (True, True), (True, False)])
def test_chunked_kl_paths_match_reference(retain, fused):
    rows, active_rows, hidden, vocab = 9, 7, 16, 4097
    hidden_states, weight, base, active = _projection_inputs(
        rows, active_rows, hidden, vocab
    )
    reference_loss, reference_grad = _chunked(
        hidden_states, weight, base, active, retain=False, fused=False
    )
    actual_loss, actual_grad = _chunked(
        hidden_states, weight, base, active, retain=retain, fused=fused
    )
    torch.testing.assert_close(actual_loss, reference_loss, rtol=2e-3, atol=2e-3)
    _assert_gradient_close(actual_grad, reference_grad, "draft")
    assert torch.equal(actual_grad[active_rows:],
                       torch.zeros_like(actual_grad[active_rows:]))


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="requires two GPUs")
@pytest.mark.parametrize("retain", [False, True])
def test_noncurrent_device_context(retain):
    rows, active_rows, hidden, vocab = 9, 7, 16, 4097
    torch.cuda.set_device(0)
    device = torch.device("cuda:1")
    hidden_states, weight, base, active = _projection_inputs(
        rows, active_rows, hidden, vocab, device=device
    )
    torch.cuda.set_device(0)
    try:
        loss, gradient = _chunked(
            hidden_states, weight, base, active, retain=retain, fused=True
        )
        assert loss.device == device and gradient.device == device
        reference_loss, reference_grad = _chunked(
            hidden_states, weight, base, active, retain=False, fused=False
        )
        torch.testing.assert_close(loss, reference_loss, rtol=2e-3, atol=2e-3)
        _assert_gradient_close(gradient, reference_grad, "noncurrent draft")
    finally:
        torch.cuda.set_device(0)


def test_chunked_kl_empty_active_rows_are_neutral():
    hidden = torch.randn(3, 16, device="cuda", dtype=torch.bfloat16)
    weight = torch.randn(127, 16, device="cuda", dtype=torch.bfloat16)
    draft = torch.randn(3, 127, device="cuda", dtype=torch.bfloat16,
                        requires_grad=True)
    active = torch.empty(0, device="cuda", dtype=torch.long)
    loss = _ChunkedForwardKL.apply(draft, hidden, weight, 1.0, 4, active, True, True)
    assert torch.equal(loss, torch.zeros_like(loss))
    loss.sum().backward()
    assert torch.equal(draft.grad, torch.zeros_like(draft.grad))


def test_chunked_kl_autocast_projection_uses_bf16():
    hidden = torch.randn(5, 16, device="cuda", dtype=torch.float32)
    weight = torch.randn(4097, 16, device="cuda", dtype=torch.float32)
    base = _logits(5, 4097, seed=11)
    active = torch.arange(5, device="cuda")
    with torch.autocast("cuda", dtype=torch.bfloat16):
        assert _projection_dtype(hidden) == torch.bfloat16
        fused_loss, fused_grad = _chunked(
            hidden, weight, base, active, retain=True, fused=True
        )
        reference_loss, reference_grad = _chunked(
            hidden, weight, base, active, retain=False, fused=False
        )
    torch.testing.assert_close(fused_loss, reference_loss, rtol=2e-3, atol=2e-3)
    _assert_gradient_close(fused_grad, reference_grad, "draft")


def test_use_fused_jetspec_kl_guards():
    draft = _logits(2, 127)
    weight = torch.randn(127, 16, device="cuda", dtype=torch.bfloat16)
    assert use_fused_jetspec_kl(draft, weight, torch.bfloat16, 1.0)
    assert not use_fused_jetspec_kl(draft, weight, torch.float32, 1.0)
    assert not use_fused_jetspec_kl(draft.float(), weight, torch.float32, 1.0)
    assert not use_fused_jetspec_kl(draft.t(), weight, torch.bfloat16, 1.0)
    assert not use_fused_jetspec_kl(draft, weight, torch.bfloat16, 0.0)


def test_chunked_kl_fused_guards_fail_closed():
    hidden, weight, base, active = _projection_inputs(4, 3, 16, 127)
    for draft in (base.float(), base.t(), base.cpu()):
        with pytest.raises(ValueError):
            _ChunkedForwardKL.apply(
                draft, hidden, weight, 1.0, 2, active, False, True
            )


def _jetspec_model(**kwargs):
    from aspec.models.draft.jetspec import JetSpecConfig, JetSpecDraftModel
    from aspec.models.jetspec import JetSpecModel

    config = JetSpecConfig(
        hidden_size=16, intermediate_size=32, num_hidden_layers=1,
        num_attention_heads=1, num_key_value_heads=1, head_dim=16, vocab_size=4097,
        num_target_layers=1, target_hidden_size=16, target_num_hidden_layers=4,
        target_layer_ids=[1], mask_token_id=4096, max_position_embeddings=128,
        block_size=5,
    )
    draft = JetSpecDraftModel(config).cuda().bfloat16()
    draft.embed_tokens.requires_grad_(False)
    return JetSpecModel(
        draft, block_size=5, num_anchors=2, attention_backend="sdpa",
        ce_loss_alpha=0.0, l1_loss_alpha=0.0, distillation_temperature=1.0,
        kl_chunk_rows=4, **kwargs,
    )


def _model_inputs(length=12, batch=1, seed=31):
    generator = torch.Generator(device="cuda").manual_seed(seed)
    ids = torch.arange(batch * length, device="cuda").reshape(batch, length)
    return dict(
        input_ids=ids,
        hidden_states_list=torch.randn(batch, length, 16, device="cuda",
                                       dtype=torch.bfloat16, generator=generator),
        loss_mask=torch.ones_like(ids),
        lm_head_weight=torch.randn(4097, 16, device="cuda", dtype=torch.bfloat16,
                                   generator=generator),
        last_hidden_states=torch.randn(batch, length, 16, device="cuda",
                                       dtype=torch.bfloat16, generator=generator),
        injected_anchors=torch.tensor([[3, 5]], device="cuda").expand(batch, -1),
        injected_keep_mask=torch.ones(batch, 2, dtype=torch.bool, device="cuda"),
    )


def test_model_dispatch_reaches_the_tiled_paths(monkeypatch):
    model = _jetspec_model()
    result = model(**_model_inputs())
    assert model.last_kl_path == "tiled+retained"
    result[0].backward()
    gradients = {name: parameter.grad for name, parameter
                 in model.named_parameters() if parameter.grad is not None}

    reference = _jetspec_model()
    reference.load_state_dict(model.state_dict())
    monkeypatch.setattr("aspec.models.jetspec.use_fused_jetspec_kl",
                        lambda *args, **kwargs: False)
    expected = reference(**_model_inputs())
    assert reference.last_kl_path == "reference+retained"
    expected[0].backward()
    torch.testing.assert_close(result[0].detach(), expected[0].detach(),
                               rtol=2e-3, atol=2e-3)
    expected_gradients = {name: parameter.grad for name, parameter
                          in reference.named_parameters()
                          if parameter.grad is not None}
    assert gradients.keys() == expected_gradients.keys()
    for name, gradient in gradients.items():
        _assert_gradient_close(gradient, expected_gradients[name], name)


def test_model_dispatch_without_grad_recomputes():
    model = _jetspec_model()
    with torch.no_grad():
        result = model(**_model_inputs())
    assert model.last_kl_path == "tiled+recompute"
    assert torch.isfinite(result[0])


def test_model_dispatch_zero_budget_recomputes():
    model = _jetspec_model(teacher_logits_budget_bytes=0)
    result = model(**_model_inputs())
    assert model.last_kl_path == "tiled+recompute"
    assert torch.isfinite(result[0])


def test_model_reports_a_nan_teacher_row():
    model = _jetspec_model()
    inputs = _model_inputs()
    inputs["last_hidden_states"][0, 6] = float("nan")
    with torch.no_grad():
        result = model(**inputs)
    assert model.last_kl_path == "tiled+recompute"
    assert torch.isnan(result[0])
