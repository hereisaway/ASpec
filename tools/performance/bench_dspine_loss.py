# Copyright 2026 Ant Group Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Fixed-anchor A/B of the DSpine loss path with refinement enabled.

This runs the real DSpine model forward/backward with fixed anchors and
FlexAttention. ``--compare l1`` (default) isolates the PyTorch softmax L1
against the tiled L1 while keeping the backbone CE on the PyTorch reference;
``--compare ce`` isolates the PyTorch cross-entropy against
``ce_from_logits`` while keeping the merged tiled L1 and teacher projection
reuse fixed in both cells. The vocabulary and prediction-row count match the
Qwen3-8B recipe shape (151936 vocab, 128 blocks x 15 positions); the hidden
width is reduced so the comparison stays loss-path focused and fast. It does
not run Target inference, transport, an optimizer, convergence, acceptance or
serving throughput.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys

import torch

import aspec.models.dspine as dspine_module
from aspec.models.draft.dspine import DSpineConfig, DSpineDraftModel
from aspec.models.dspine import DSpineModel

# The L1 A/B keeps the original 1e-3 loss/gradient gate. The CE A/B compares
# PyTorch BF16 cross-entropy with the FP32 tiled epilogue; the observed
# full-loss-path gradient relative L2 is about 1.3e-3, so its gradient gate is
# 1e-2 while its loss gate stays at 1e-3.
_L1_LOSS_PARITY_TOL = 1e-3
_L1_GRADIENT_PARITY_TOL = 1e-3
_CE_LOSS_PARITY_TOL = 1e-3
_CE_GRADIENT_PARITY_TOL = 1e-2


def _summary(values):
    return {
        "median_ms": statistics.median(values),
        "mean_ms": statistics.fmean(values),
        "min_ms": min(values),
        "max_ms": max(values),
        "samples": len(values),
    }


def _arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--anchors", type=int, default=128)
    parser.add_argument("--block-size", type=int, default=16)
    parser.add_argument("--seq-len", type=int, default=512)
    parser.add_argument("--vocab", type=int, default=151936)
    parser.add_argument("--hidden", type=int, default=64)
    parser.add_argument("--layers", type=int, default=2)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--kv-heads", type=int, default=2)
    parser.add_argument("--head-dim", type=int, default=16)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--iters", type=int, default=5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--compare", choices=("l1", "ce"), default="l1",
                        help="operator dimension to A/B while holding the other fixed")
    parser.add_argument("--out", default="dspine_loss_bench.json")
    args = parser.parse_args()
    for name in ("anchors", "block_size", "seq_len", "vocab", "hidden", "layers",
                 "heads", "kv_heads", "head_dim", "warmup", "iters"):
        if getattr(args, name) <= 0:
            parser.error(f"{name} must be positive")
    if args.hidden != args.heads * args.head_dim:
        parser.error("hidden must equal heads * head-dim")
    if args.heads % args.kv_heads:
        parser.error("heads must be divisible by kv-heads")
    if args.anchors * 2 + args.block_size > args.seq_len:
        parser.error("fixed anchors must fit in seq-len")
    return args


def _make_model(args):
    config = DSpineConfig(
        hidden_size=args.hidden,
        intermediate_size=args.hidden * 2,
        num_hidden_layers=args.layers,
        num_attention_heads=args.heads,
        num_key_value_heads=args.kv_heads,
        head_dim=args.head_dim,
        vocab_size=args.vocab,
        num_target_layers=1,
        target_hidden_size=args.hidden,
        target_num_hidden_layers=4,
        target_layer_ids=[1],
        mask_token_id=args.vocab - 1,
        max_position_embeddings=args.seq_len,
        block_size=args.block_size,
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
        draft,
        block_size=args.block_size,
        num_anchors=args.anchors,
        attention_backend="flex_attention",
    )
    return model.to(device="cuda", dtype=torch.bfloat16)


def _make_inputs(args):
    generator = torch.Generator(device="cuda").manual_seed(args.seed)
    anchors = (torch.arange(args.anchors, device="cuda") * 2).unsqueeze(0)
    return {
        "input_ids": torch.randint(
            1, args.vocab - 1, (1, args.seq_len), device="cuda",
            generator=generator),
        "hidden_states_list": torch.randn(
            1, args.seq_len, args.hidden, device="cuda",
            dtype=torch.bfloat16, generator=generator),
        "loss_mask": torch.ones(1, args.seq_len, device="cuda"),
        "lm_head_weight": torch.randn(
            args.vocab, args.hidden, device="cuda", dtype=torch.bfloat16,
            generator=generator),
        "last_hidden_states": torch.randn(
            1, args.seq_len, args.hidden, device="cuda",
            dtype=torch.bfloat16, generator=generator),
        "injected_anchors": anchors,
        "injected_keep_mask": torch.ones(
            1, args.anchors, dtype=torch.bool, device="cuda"),
    }


def _grad_fingerprint(model):
    return {
        name: param.grad.detach().clone()
        for name, param in model.named_parameters()
        if param.grad is not None
    }


def _run_cell(name, args, model, inputs, fused):
    real_use = dspine_module.use_sm90_tiled_l1
    real_ce = dspine_module.use_fused_ce
    reuse = model._reuse_context_teacher_projection
    if args.compare == "l1":
        # Isolate L1: the reference CE epoch predates the tiled CE epilogue.
        model._reuse_context_teacher_projection = fused and reuse
        dspine_module.use_sm90_tiled_l1 = real_use if fused else (lambda *_: False)
        dspine_module.use_fused_ce = lambda *_: False
    else:
        # Isolate CE while keeping the merged tiled L1 and teacher reuse fixed.
        model._reuse_context_teacher_projection = reuse
        dspine_module.use_sm90_tiled_l1 = real_use
        dspine_module.use_fused_ce = real_ce if fused else (lambda *_: False)
    try:
        def step():
            model.zero_grad(set_to_none=True)
            loss, *_ = model(**inputs, global_step=0, total_steps=1)
            loss.backward()
            return loss.detach()

        for _ in range(args.warmup):
            step()
        torch.cuda.synchronize()
        expected_backend = "tiled_fp32" if fused else "torch"
        expected_l1 = expected_backend if args.compare == "l1" else "tiled_fp32"
        expected_ce = expected_backend if args.compare == "ce" else "torch"
        if (model.l1_loss_backend != expected_l1
                or model.ce_loss_backend != expected_ce):
            raise SystemExit(
                f"{name} cell selected l1={model.l1_loss_backend!r} "
                f"ce={model.ce_loss_backend!r}, expected l1={expected_l1!r} "
                f"ce={expected_ce!r}; refusing an invalid comparison"
            )
        model.zero_grad(set_to_none=True)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        baseline = torch.cuda.memory_allocated()

        times = []
        last_loss = None
        for _ in range(args.iters):
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            last_loss = step()
            end.record()
            end.synchronize()
            times.append(start.elapsed_time(end))

        torch.cuda.synchronize()
        peak_extra = torch.cuda.max_memory_allocated() - baseline
        grads = _grad_fingerprint(model)
        grad_norm = math.sqrt(
            sum(float(g.float().pow(2).sum()) for g in grads.values())
        )
        return {
            "cell": name,
            "backend": (model.ce_loss_backend if args.compare == "ce"
                        else model.l1_loss_backend),
            "l1_backend": model.l1_loss_backend,
            "ce_backend": model.ce_loss_backend,
            "timing": _summary(times),
            "raw_ms": times,
            "peak_extra_bytes": int(peak_extra),
            "fingerprint": {"loss": float(last_loss), "grad_norm": grad_norm},
            "grads": grads,
        }
    finally:
        model._reuse_context_teacher_projection = reuse
        dspine_module.use_sm90_tiled_l1 = real_use
        dspine_module.use_fused_ce = real_ce


def main():
    args = _arguments()
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required")
    if not torch.cuda.get_device_capability(0) == (9, 0):
        raise SystemExit("this benchmark requires an SM90 device")
    torch.cuda.set_device(0)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    model = _make_model(args)
    inputs = _make_inputs(args)

    results = []
    for name, fused in (("reference", False), ("fused", True)):
        torch.cuda.empty_cache()
        results.append(_run_cell(name, args, model, inputs, fused))
        torch.cuda.synchronize()

    by_cell = {result["cell"]: result for result in results}
    reference = by_cell["reference"]
    fused = by_cell["fused"]
    loss_rel = abs(
        fused["fingerprint"]["loss"] - reference["fingerprint"]["loss"]
    ) / max(abs(reference["fingerprint"]["loss"]), 1e-12)
    ref_grads = reference.pop("grads")
    fused_grads = fused.pop("grads")
    grad_diff_sq = 0.0
    grad_ref_sq = 0.0
    for name, ref_grad in ref_grads.items():
        fused_grad = fused_grads.get(name)
        if fused_grad is None:
            raise SystemExit(f"missing fused gradient for {name}")
        grad_diff_sq += float((fused_grad.float() - ref_grad.float()).pow(2).sum())
        grad_ref_sq += float(ref_grad.float().pow(2).sum())
    grad_l2_rel = math.sqrt(grad_diff_sq) / math.sqrt(max(grad_ref_sq, 1e-12))
    saving_ms = reference["timing"]["median_ms"] - fused["timing"]["median_ms"]
    if args.compare == "ce":
        loss_tol, grad_tol = _CE_LOSS_PARITY_TOL, _CE_GRADIENT_PARITY_TOL
    else:
        loss_tol, grad_tol = _L1_LOSS_PARITY_TOL, _L1_GRADIENT_PARITY_TOL
    report = {
        "script": "tools/performance/bench_dspine_loss.py",
        "scope": "fixed-anchor DSpine loss-path A/B with FlexAttention and "
                 "refinement enabled, recipe vocab/row shape with reduced hidden "
                 "width; no Target inference, transport, optimizer, convergence, "
                 "acceptance or serving claims",
        "config": {
            "compare": args.compare,
            "anchors": args.anchors,
            "block_size": args.block_size,
            "seq_len": args.seq_len,
            "vocab": args.vocab,
            "hidden": args.hidden,
            "layers": args.layers,
            "heads": args.heads,
            "kv_heads": args.kv_heads,
            "head_dim": args.head_dim,
            "rows": args.anchors * (args.block_size - 1),
            "warmup": args.warmup,
            "iters": args.iters,
            "seed": args.seed,
        },
        "hardware": {
            "device": torch.cuda.get_device_name(0),
            "capability": list(torch.cuda.get_device_capability(0)),
            "total_memory_bytes": torch.cuda.get_device_properties(0).total_memory,
        },
        "software": {
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "triton": getattr(sys.modules.get("triton"), "__version__", None),
            "python": sys.version.split()[0],
        },
        "execution_order": [result["cell"] for result in results],
        "results": results,
        "derived": {
            "saving_ms": saving_ms,
            "speedup": reference["timing"]["median_ms"] / fused["timing"]["median_ms"],
            "loss_rel_delta": loss_rel,
            "grad_l2_rel_delta": grad_l2_rel,
            "peak_saving_bytes": (
                reference["peak_extra_bytes"] - fused["peak_extra_bytes"]
            ),
        },
        "loss_parity_tolerance": loss_tol,
        "gradient_parity_tolerance": grad_tol,
        "gradient_parity_note": (
            "L1 A/B keeps the original 1e-3 loss/gradient gate; CE compares "
            "PyTorch BF16 cross-entropy with the FP32 tiled epilogue, whose "
            "observed loss-path gradient relative L2 is about 1.3e-3, so CE "
            "uses a 1e-2 gradient gate with a 1e-3 loss gate."
        ),
    }
    text = json.dumps(report, indent=2, sort_keys=True)
    print(text)
    with open(args.out, "w", encoding="utf-8") as handle:
        handle.write(text + "\n")
    if not (loss_rel <= loss_tol and grad_l2_rel <= grad_tol):
        raise SystemExit(
            f"fused loss/full-gradient fingerprint diverged beyond "
            f"loss={loss_tol:g} gradient={grad_tol:g}; the "
            f"timings in {args.out} do not describe the same objective"
        )


if __name__ == "__main__":
    main()
