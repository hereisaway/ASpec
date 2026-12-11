# Copyright 2026 Ant Group Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""GPU parity and edge cases for the from-logits fused CE used by Domino.

Run with ``ASPEC_RUN_GPU_INTEGRATION=1`` on a CUDA device.  The reference is
Torch's BF16 cross-entropy over the same logits.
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

import aspec.models.domino as domino_module  # noqa: E402
from aspec.models.domino import DominoModel  # noqa: E402
from aspec.models.draft.domino import DominoConfig, DominoDraftModel  # noqa: E402
from aspec.models.ops.fused_ce import (  # noqa: E402
    ce_from_logits,
    parts_ce_from_logits,
    use_fused_ce,
    use_parts_ce,
)


def _tensors(rows, vocab, seed=0, scale=1.0):
    generator = torch.Generator(device="cuda").manual_seed(seed)
    logits = torch.randn(rows, vocab, device="cuda", dtype=torch.bfloat16,
                         generator=generator) * scale
    targets = torch.randint(0, vocab, (rows,), device="cuda", generator=generator)
    return logits, targets


def _reference(logits, targets):
    logits_f32 = logits.float()
    return (F.cross_entropy(logits_f32, targets, reduction="none"),
            (logits_f32.argmax(-1) == targets).float())


def _assert_gradient_close(actual, expected, name):
    assert torch.isfinite(actual).all(), f"{name} has non-finite values"
    error = ((actual.float() - expected.float()).norm()
             / expected.float().norm().clamp_min(1e-6))
    assert error < 2e-2, f"{name} relative norm error {error.item():.4f}"
    scale = expected.float().abs().max().clamp_min(1e-8)
    max_abs = (actual.float() - expected.float()).abs().max()
    assert max_abs <= 2e-2 * scale, (
        f"{name} max abs error {max_abs.item():.6f} exceeds 2% of scale "
        f"{scale.item():.6f}"
    )


@pytest.mark.parametrize("vocab,rows", [(4097, 64), (16385, 65), (151936, 64)])
def test_ce_matches_torch(vocab, rows):
    logits, targets = _tensors(rows, vocab, seed=vocab + rows)
    assert use_fused_ce(logits, targets)
    nll, hits = ce_from_logits(logits, targets)
    ref_nll, ref_hits = _reference(logits, targets)
    torch.testing.assert_close(nll, ref_nll, rtol=1e-4, atol=1e-5)
    assert torch.equal(hits, ref_hits)


@pytest.mark.parametrize("vocab", [3, 127, 4097, 16385])
def test_vocab_not_divisible_by_block(vocab):
    logits, targets = _tensors(65, vocab, seed=vocab)
    if logits.shape[0] < 64:
        pytest.skip("fused CE requires at least 64 rows")
    nll, hits = ce_from_logits(logits, targets)
    ref_nll, ref_hits = _reference(logits, targets)
    torch.testing.assert_close(nll, ref_nll, rtol=1e-4, atol=1e-5)
    assert torch.equal(hits, ref_hits)


def test_gradient_matches_torch():
    logits, targets = _tensors(64, 4097, seed=11)
    logits_ref = logits.detach().clone().requires_grad_(True)
    logits_fused = logits.detach().clone().requires_grad_(True)
    weights = torch.rand(64, device="cuda", dtype=torch.float32) + 0.5

    ref_nll, _ = _reference(logits_ref, targets)
    (ref_nll * weights).sum().backward()
    fused_nll, _ = ce_from_logits(logits_fused, targets)
    (fused_nll * weights).sum().backward()

    torch.testing.assert_close(fused_nll, ref_nll, rtol=1e-4, atol=1e-5)
    _assert_gradient_close(logits_fused.grad, logits_ref.grad, "logits")


def _compose_correction(base, delta, suffix_start, block_size):
    rows, vocab = base.shape
    suffix_len = block_size - suffix_start
    blocks = base.reshape(-1, block_size, vocab)
    suffix = delta.reshape(-1, suffix_len, vocab)
    corrected = blocks.clone()
    corrected[:, suffix_start:, :] = blocks[:, suffix_start:, :] + suffix
    return corrected.reshape(rows, vocab)


def test_parts_ce_matches_materialized_reference():
    block_size, suffix_start = 16, 1
    rows, vocab = 128, 4097
    generator = torch.Generator(device="cuda").manual_seed(51)
    base = torch.randn(rows, vocab, device="cuda", dtype=torch.bfloat16,
                       generator=generator)
    suffix_len = block_size - suffix_start
    delta = torch.randn((rows // block_size) * suffix_len, vocab, device="cuda",
                        dtype=torch.bfloat16, generator=generator)
    targets = torch.randint(0, vocab, (rows,), device="cuda", generator=generator)
    base_weights = torch.rand(rows, device="cuda") + 0.5
    corrected_weights = torch.rand(rows, device="cuda") + 0.5

    ref_base = base.detach().clone().requires_grad_(True)
    ref_delta = delta.detach().clone().requires_grad_(True)
    ref_corrected = _compose_correction(ref_base, ref_delta, suffix_start, block_size)
    ref_base_nll, ref_base_hits = ce_from_logits(ref_base, targets)
    ref_corrected_nll, ref_corrected_hits = ce_from_logits(ref_corrected, targets)
    (
        (ref_base_nll * base_weights).sum()
        + (ref_corrected_nll * corrected_weights).sum()
    ).backward()

    parts_base = base.detach().clone().requires_grad_(True)
    parts_delta = delta.detach().clone().requires_grad_(True)
    assert use_parts_ce(
        parts_base, parts_delta, targets,
        suffix_start=suffix_start, block_size=block_size)
    base_nll, base_hits, corrected_nll, corrected_hits = parts_ce_from_logits(
        parts_base, parts_delta, targets,
        suffix_start=suffix_start, block_size=block_size)
    (
        (base_nll * base_weights).sum()
        + (corrected_nll * corrected_weights).sum()
    ).backward()

    torch.testing.assert_close(base_nll, ref_base_nll, rtol=1e-4, atol=1e-5)
    torch.testing.assert_close(
        corrected_nll, ref_corrected_nll, rtol=1e-4, atol=1e-5)
    assert torch.equal(base_hits, ref_base_hits)
    assert torch.equal(corrected_hits, ref_corrected_hits)
    _assert_gradient_close(parts_base.grad, ref_base.grad, "parts base")
    _assert_gradient_close(parts_delta.grad, ref_delta.grad, "parts delta")

    prefix = (torch.arange(rows, device="cuda") % block_size) < suffix_start
    assert torch.equal(corrected_nll[prefix], base_nll[prefix])


def test_parts_ce_rejects_bad_delta_shape():
    base, targets = _tensors(128, 4097, seed=61)
    delta = torch.randn(127, 4097, device="cuda", dtype=torch.bfloat16)
    assert not use_parts_ce(base, delta, targets, suffix_start=1, block_size=16)
    with pytest.raises(ValueError):
        parts_ce_from_logits(
            base, delta, targets, suffix_start=1, block_size=16)


def test_parts_ce_rejects_wrong_delta_vocab():
    base, targets = _tensors(128, 4097, seed=63)
    delta = torch.randn(
        (128 // 16) * 15, 8193, device="cuda", dtype=torch.bfloat16)
    assert not use_parts_ce(base, delta, targets, suffix_start=1, block_size=16)
    with pytest.raises(ValueError):
        parts_ce_from_logits(
            base, delta, targets, suffix_start=1, block_size=16)


def test_parts_ce_unused_corrected_branch_does_not_poison_base_gradient():
    block_size, suffix_start = 16, 1
    rows, vocab = 64, 4097
    base, targets = _tensors(rows, vocab, seed=71)
    delta = torch.randn(
        (rows // block_size) * (block_size - suffix_start), vocab,
        device="cuda", dtype=torch.bfloat16)
    delta[0] = float("nan")

    ref_base = base.detach().clone().requires_grad_(True)
    ref_nll, _ = ce_from_logits(ref_base, targets)
    ref_nll.sum().backward()

    parts_base = base.detach().clone().requires_grad_(True)
    parts_delta = delta.detach().clone().requires_grad_(True)
    base_nll, _, _, _ = parts_ce_from_logits(
        parts_base, parts_delta, targets,
        suffix_start=suffix_start, block_size=block_size)
    base_nll.sum().backward()

    assert torch.isfinite(parts_base.grad).all()
    _assert_gradient_close(parts_base.grad, ref_base.grad, "base-only parts")


def test_parts_ce_zero_weight_nan_row_matches_reference():
    block_size, suffix_start = 16, 1
    rows, vocab = 64, 4097
    base, targets = _tensors(rows, vocab, seed=81)
    delta = torch.randn(
        (rows // block_size) * (block_size - suffix_start), vocab,
        device="cuda", dtype=torch.bfloat16)
    delta[0] = float("nan")
    base_weights = torch.rand(rows, device="cuda") + 0.5
    corrected_weights = torch.rand(rows, device="cuda") + 0.5
    # Base row 1 is the first suffix row and maps to delta row 0.
    corrected_weights[1] = 0.0

    ref_base = base.detach().clone().requires_grad_(True)
    ref_delta = delta.detach().clone().requires_grad_(True)
    ref_corrected = _compose_correction(ref_base, ref_delta, suffix_start, block_size)
    ref_base_nll, _ = ce_from_logits(ref_base, targets)
    ref_corrected_nll, _ = ce_from_logits(ref_corrected, targets)
    (
        (ref_base_nll * base_weights).sum()
        + (ref_corrected_nll * corrected_weights).sum()
    ).backward()

    parts_base = base.detach().clone().requires_grad_(True)
    parts_delta = delta.detach().clone().requires_grad_(True)
    base_nll, _, corrected_nll, _ = parts_ce_from_logits(
        parts_base, parts_delta, targets,
        suffix_start=suffix_start, block_size=block_size)
    (
        (base_nll * base_weights).sum()
        + (corrected_nll * corrected_weights).sum()
    ).backward()

    # A zero per-row weight still propagates NaN through the branch that
    # participates, exactly like two separate CE backward passes.
    assert torch.equal(torch.isnan(parts_base.grad), torch.isnan(ref_base.grad))
    assert torch.equal(torch.isnan(parts_delta.grad), torch.isnan(ref_delta.grad))
    finite_base = torch.isfinite(ref_base.grad)
    finite_delta = torch.isfinite(ref_delta.grad)
    _assert_gradient_close(
        parts_base.grad[finite_base], ref_base.grad[finite_base],
        "zero-weight base")
    _assert_gradient_close(
        parts_delta.grad[finite_delta], ref_delta.grad[finite_delta],
        "zero-weight delta")


def test_parts_ce_hit_outputs_are_not_swapped():
    block_size, suffix_start = 16, 1
    rows, vocab = 64, 4097
    generator = torch.Generator(device="cuda").manual_seed(91)
    base = torch.randn(rows, vocab, device="cuda", dtype=torch.bfloat16,
                       generator=generator)
    delta = torch.randn(
        (rows // block_size) * (block_size - suffix_start), vocab,
        device="cuda", dtype=torch.bfloat16, generator=generator)
    targets = torch.randint(0, vocab, (rows,), device="cuda", generator=generator)
    target_b, target_c = int(targets[1]), int(targets[2])
    wrong_b, wrong_c = (target_b + 1) % vocab, (target_c + 1) % vocab
    # Row 1: backbone misses, the delta turns it into a corrected hit.
    base[1] = -5.0
    base[1, target_b] = -10.0
    base[1, wrong_b] = 5.0
    delta[0] = 0.0
    delta[0, target_b] = 20.0
    # Row 2: backbone hits, the delta turns it into a corrected miss.
    base[2] = -5.0
    base[2, target_c] = 10.0
    base[2, wrong_c] = 5.0
    delta[1] = 0.0
    delta[1, target_c] = -20.0

    corrected = _compose_correction(base, delta, suffix_start, block_size)
    _, ref_base_hits = ce_from_logits(base, targets)
    _, ref_corrected_hits = ce_from_logits(corrected, targets)
    _, base_hits, _, corrected_hits = parts_ce_from_logits(
        base, delta, targets, suffix_start=suffix_start, block_size=block_size)

    assert ref_base_hits[1] == 0 and ref_corrected_hits[1] == 1
    assert ref_base_hits[2] == 1 and ref_corrected_hits[2] == 0
    assert base_hits[1] == 0 and corrected_hits[1] == 1
    assert base_hits[2] == 1 and corrected_hits[2] == 0
    assert torch.equal(base_hits, ref_base_hits)
    assert torch.equal(corrected_hits, ref_corrected_hits)


def test_parts_ce_allows_short_delta_table():
    block_size, suffix_start = 16, 1
    base, targets = _tensors(64, 4097, seed=62)
    delta = torch.randn(
        (64 // block_size) * (block_size - suffix_start), 4097,
        device="cuda", dtype=torch.bfloat16)
    assert use_parts_ce(
        base, delta, targets, suffix_start=suffix_start, block_size=block_size)
    base_nll, _, corrected_nll, _ = parts_ce_from_logits(
        base, delta, targets, suffix_start=suffix_start, block_size=block_size)
    assert base_nll.shape == corrected_nll.shape == (64,)


def test_large_logits_are_finite():
    logits, targets = _tensors(64, 4097, seed=13, scale=100.0)
    nll, _ = ce_from_logits(logits, targets)
    ref_nll, _ = _reference(logits, targets)
    assert torch.isfinite(nll).all()
    torch.testing.assert_close(nll, ref_nll, rtol=5e-3, atol=5e-2)


def test_nan_row_propagates():
    logits, targets = _tensors(2, 4097, seed=17)
    logits[0, 31] = float("nan")
    # The op requires 64 rows; pad the batch and keep the NaN row observable.
    pad_logits = torch.zeros(64, 4097, device="cuda", dtype=torch.bfloat16)
    pad_targets = torch.zeros(64, device="cuda", dtype=torch.int64)
    pad_logits[:2] = logits
    pad_targets[:2] = targets
    pad_targets[0] = 31
    nll, hits = ce_from_logits(pad_logits, pad_targets)
    ref_nll, ref_hits = _reference(pad_logits, pad_targets)
    assert torch.isnan(nll[0])
    assert hits[0].item() == 1
    assert torch.equal(hits, ref_hits)
    torch.testing.assert_close(nll[1:], ref_nll[1:], rtol=1e-4, atol=1e-5)


def test_nan_in_final_partial_tile_propagates_through_row():
    logits = torch.zeros(64, 4097, device="cuda", dtype=torch.bfloat16)
    logits[0, -1] = float("nan")
    targets = torch.zeros(64, device="cuda", dtype=torch.int64)

    logits_ref = logits.detach().clone().requires_grad_(True)
    ref_nll = F.cross_entropy(logits_ref.float(), targets, reduction="none")
    ref_nll.sum().backward()

    logits_fused = logits.detach().clone().requires_grad_(True)
    nll, _ = ce_from_logits(logits_fused, targets)
    nll.sum().backward()

    assert torch.isnan(nll[0])
    assert torch.isnan(ref_nll[0])
    # The NaN is in a final partial tile whose max is -inf; PyTorch still
    # propagates it through the whole row, so every gradient there is NaN.
    assert torch.isnan(logits_fused.grad[0]).all()
    assert torch.isnan(logits_ref.grad[0]).all()
    torch.testing.assert_close(nll[1:], ref_nll[1:], rtol=1e-4, atol=1e-5)


def test_all_negative_inf_row_propagates_nan():
    logits = torch.full((64, 4097), float("-inf"), device="cuda",
                        dtype=torch.bfloat16)
    targets = torch.zeros(64, device="cuda", dtype=torch.int64)
    nll, _ = ce_from_logits(logits, targets)
    assert torch.isnan(nll).all()


def test_non_contiguous_logits_fall_back():
    logits = torch.randn(64, 8194, device="cuda", dtype=torch.bfloat16)[:, ::2]
    targets = torch.zeros(64, device="cuda", dtype=torch.int64)
    assert not use_fused_ce(logits, targets)
    with pytest.raises(ValueError):
        ce_from_logits(logits, targets)


def _make_domino_model(lambda_base=0.3):
    config = DominoConfig(
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=1,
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
        rms_norm_eps=1e-6,
        emb_dim=6,
        gru_hidden_dim=8,
        shift_label=True,
        pure_draft_prefix_len=1,
    )
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(17)
        draft = DominoDraftModel(config)
        draft.embed_tokens.requires_grad_(False)
    return DominoModel(
        draft,
        block_size=config.block_size,
        num_anchors=8,
        attention_backend="sdpa",
        loss_decay_gamma=0.0,
        lambda_base=lambda_base,
    )


def _make_domino_inputs():
    generator = torch.Generator(device="cuda").manual_seed(31)
    input_ids = torch.arange(1, 33, device="cuda").reshape(1, 32)
    return {
        "input_ids": input_ids,
        "hidden_states_list": torch.randn(
            1, 32, 32, device="cuda", dtype=torch.bfloat16, generator=generator),
        "loss_mask": torch.ones_like(input_ids),
        "lm_head_weight": torch.randn(
            4097, 32, device="cuda", dtype=torch.bfloat16, generator=generator),
        "last_hidden_states": torch.randn(
            1, 32, 32, device="cuda", dtype=torch.bfloat16, generator=generator),
        "injected_anchors": torch.tensor(
            [[2, 5, 8, 11, 14, 17, 20, 23]], device="cuda"),
        "injected_keep_mask": torch.ones(
            1, 8, dtype=torch.bool, device="cuda"),
    }


def _run_dispatch_comparison(model, inputs, monkeypatch):
    real_use = domino_module.use_fused_ce

    monkeypatch.setattr(domino_module, "use_fused_ce", lambda *_: False)
    loss_ref, *_ = model(**inputs)
    loss_ref.backward()
    grads_ref = {
        name: param.grad.detach().clone()
        for name, param in model.named_parameters()
        if param.grad is not None
    }
    model.zero_grad(set_to_none=True)

    real_parts = domino_module.parts_ce_from_logits
    calls = []

    def counted_parts(base_logits, delta, targets, **kwargs):
        calls.append(1)
        return real_parts(base_logits, delta, targets, **kwargs)

    def reject_materialized(*args, **kwargs):
        raise AssertionError("parts CE must not materialize corrected logits")

    # Restore the real predicate; the count proves the two branches shared one
    # parts launch and that no corrected logits tensor was built.
    monkeypatch.setattr(domino_module, "use_fused_ce", real_use)
    monkeypatch.setattr(domino_module, "parts_ce_from_logits", counted_parts)
    monkeypatch.setattr(model.draft_model, "apply_correction", reject_materialized)
    monkeypatch.setattr(model.draft_model, "correct_logits", reject_materialized)

    real_argmax = torch.argmax
    argmax_calls = []

    def counted_argmax(*args, **kwargs):
        argmax_calls.append(1)
        return real_argmax(*args, **kwargs)

    monkeypatch.setattr(torch, "argmax", counted_argmax)
    loss_fused, *_ = model(**inputs)
    loss_fused.backward()
    monkeypatch.setattr(torch, "argmax", real_argmax)

    assert len(calls) == 1
    assert not argmax_calls
    assert model._last_corrected_hits is not None
    torch.testing.assert_close(loss_fused, loss_ref, rtol=2e-2, atol=2e-3)
    for name, param in model.named_parameters():
        if param.grad is None:
            assert name not in grads_ref
            continue
        assert name in grads_ref, name
        _assert_gradient_close(param.grad, grads_ref[name], name)


def test_domino_dispatch_matches_reference(monkeypatch):
    model = _make_domino_model().to(device="cuda")
    inputs = _make_domino_inputs()
    model.train()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        _run_dispatch_comparison(model, inputs, monkeypatch)


@pytest.mark.parametrize("lambda_base", [0.0, 0.3, 1.0])
def test_domino_bf16_dispatch_matches_reference(monkeypatch, lambda_base):
    model = _make_domino_model(lambda_base=lambda_base).to(
        device="cuda", dtype=torch.bfloat16)
    inputs = _make_domino_inputs()
    model.train()
    _run_dispatch_comparison(model, inputs, monkeypatch)


def _fail_both_argmax(monkeypatch, calls):
    def fail_argmax(*args, **kwargs):
        calls.append(1)
        raise AssertionError("fused hits should avoid both argmax entry points")

    monkeypatch.setattr(torch, "argmax", fail_argmax)
    monkeypatch.setattr(torch.Tensor, "argmax", fail_argmax)


def test_domino_backbone_metrics_reuse_fused_hits(monkeypatch):
    model = _make_domino_model().to(device="cuda")
    model.collect_extra_position_metrics = True
    inputs = _make_domino_inputs()
    model.train()

    argmax_calls = []
    _fail_both_argmax(monkeypatch, argmax_calls)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        loss, *_ = model(**inputs)
        loss.backward()

    assert not argmax_calls
    assert model._last_corrected_hits is not None
    assert model._last_backbone_hits is not None
    assert "backbone_acc_pp" in model._last_extra_position_metrics


def test_domino_eval_metrics_match_reference_path(monkeypatch):
    model = _make_domino_model().to(device="cuda")
    model.collect_extra_position_metrics = True
    inputs = _make_domino_inputs()
    model.train()
    real_use = domino_module.use_fused_ce

    with torch.autocast("cuda", dtype=torch.bfloat16):
        monkeypatch.setattr(domino_module, "use_fused_ce", lambda *_: False)
        _, acc_ref, _, acc_pp_ref, _, _, _ = model(**inputs)
        backbone_ref = model._last_extra_position_metrics["backbone_acc_pp"]

        monkeypatch.setattr(domino_module, "use_fused_ce", real_use)
        argmax_calls = []
        _fail_both_argmax(monkeypatch, argmax_calls)
        _, acc_fused, _, acc_pp_fused, _, _, _ = model(**inputs)
        backbone_fused = model._last_extra_position_metrics["backbone_acc_pp"]

    assert not argmax_calls
    torch.testing.assert_close(acc_fused, acc_ref)
    torch.testing.assert_close(acc_pp_fused, acc_pp_ref)
    torch.testing.assert_close(backbone_fused, backbone_ref)


def test_domino_fused_metrics_use_branch_specific_hits(monkeypatch):
    model = _make_domino_model().to(device="cuda")
    model.collect_extra_position_metrics = True
    bsz, n_blocks, block_size = 1, 2, model.block_size
    rows = bsz * n_blocks * block_size
    corrected_logits = torch.randn(rows, 8, device="cuda")
    targets = corrected_logits.argmax(-1)
    base_logits = torch.zeros(rows, 8, device="cuda")
    row_ids = torch.arange(rows, device="cuda")
    first = rows // 2
    # Deterministic: first half matches the target, second half is wrong.
    base_logits[row_ids[:first], targets[:first]] = 10.0
    base_logits[row_ids[first:], targets[first:]] = -10.0
    wrong = (targets[first:] + 1) % base_logits.shape[1]
    base_logits[row_ids[first:], wrong] = 10.0
    corrected_hits = (corrected_logits.argmax(-1) == targets).float()
    base_hits = (base_logits.argmax(-1) == targets).float()
    assert corrected_hits.all() and base_hits.any() and not base_hits.all()
    assert not torch.equal(corrected_hits, base_hits)

    model._last_corrected_hits = corrected_hits
    binary_weights = torch.ones(
        bsz, n_blocks, block_size, device="cuda", dtype=torch.float32)
    binary_weights[0, 0, 0] = 0.0
    binary_weights[0, 1, 3] = 0.0
    count_per_position = binary_weights.sum(dim=(0, 1))
    target_ids = targets.view(bsz, n_blocks, block_size)

    argmax_calls = []
    _fail_both_argmax(monkeypatch, argmax_calls)

    correct = model._accuracy_correct(corrected_logits, targets)
    expected_correct = corrected_hits.bool()
    assert torch.equal(correct, expected_correct)
    masked_correct = expected_correct.view(bsz, n_blocks, block_size) & (
        binary_weights > 0.5)

    model._last_backbone_report = (
        torch.zeros(bsz, n_blocks, block_size, device="cuda"),
        base_hits,
        None,
    )
    metrics = model._extra_position_metrics(
        bsz=bsz,
        n_blocks=n_blocks,
        target_ids=target_ids,
        binary_weights=binary_weights,
        count_per_position=count_per_position,
    )

    expected_backbone = base_hits.view(bsz, n_blocks, block_size).bool() & (
        binary_weights > 0.5)
    expected_backbone_acc_pp = (
        expected_backbone.float().sum(dim=(0, 1))
        / count_per_position.clamp(min=1.0)
    )
    torch.testing.assert_close(
        metrics["backbone_acc_pp"], expected_backbone_acc_pp)
    assert not torch.equal(masked_correct, expected_backbone)
    assert not argmax_calls
