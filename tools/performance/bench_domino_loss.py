# Copyright 2026 Ant Group Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Domino CE epilogue benchmark on synthetic Qwen3-8B-shaped logits.

This isolates the two full-vocabulary cross-entropy branches of one Domino
training step.  It does not run the Draft backbone, Target inference, transport,
an optimizer, convergence, acceptance or serving throughput.  The reference is
Torch's BF16 ``F.cross_entropy`` over the same logits; the fused cell materializes
the corrected logits and runs two tiled ``ce_from_logits`` calls, while the parts
cell adds the suffix delta inside one tiled epilogue.

The run fails when a fused loss or an elementwise gradient relative-L2 error
moves away from the FP32 oracle, so the timings always describe the same
objective. Gradient differences are computed in a separate pass outside the
timed and peak-memory windows.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys

import torch
import torch.nn.functional as F

from aspec.models.ops.fused_ce import (
    ce_from_logits,
    parts_ce_from_logits,
    use_fused_ce,
    use_parts_ce,
)

_PARITY_TOL = 1e-3
# BF16 fused gradients versus an FP32 softmax oracle keep a small elementwise
# gap even when the loss and scalar gradient norm match exactly.
_GRAD_PARITY_TOL = 1e-2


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
    parser.add_argument("--rows", type=int, default=2048)
    parser.add_argument("--vocab", type=int, default=151936)
    parser.add_argument("--block-size", type=int, default=16)
    parser.add_argument("--suffix-start", type=int, default=1)
    parser.add_argument("--lambda-base", type=float, default=0.3)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--iters", type=int, default=20)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default="domino_loss_bench.json")
    args = parser.parse_args()
    for name in ("rows", "vocab", "block_size", "warmup", "iters"):
        if getattr(args, name) <= 0:
            parser.error(f"{name} must be positive")
    if args.rows % args.block_size != 0:
        parser.error("rows must be a multiple of block-size")
    if not 0 <= args.suffix_start < args.block_size:
        parser.error("suffix-start must be in [0, block-size)")
    if not 0.0 <= args.lambda_base <= 1.0:
        parser.error("lambda-base must be in [0, 1]")
    return args


def _make_inputs(args):
    generator = torch.Generator(device="cuda").manual_seed(args.seed)
    base = torch.randn(args.rows, args.vocab, device="cuda",
                       dtype=torch.bfloat16, generator=generator)
    suffix_len = args.block_size - args.suffix_start
    delta = torch.randn(
        (args.rows // args.block_size) * suffix_len, args.vocab, device="cuda",
        dtype=torch.bfloat16, generator=generator)
    targets = torch.randint(0, args.vocab, (args.rows,), device="cuda",
                            generator=generator)
    weights = torch.rand(args.rows, device="cuda", dtype=torch.float32,
                         generator=generator) + 0.5
    return base, delta, targets, weights


def _compose_correction(base, delta, suffix_start, block_size):
    rows, vocab = base.shape
    suffix_len = block_size - suffix_start
    blocks = base.reshape(-1, block_size, vocab)
    suffix = delta.reshape(-1, suffix_len, vocab)
    corrected = torch.cat(
        [blocks[:, :suffix_start, :], blocks[:, suffix_start:, :] + suffix],
        dim=1,
    )
    return corrected.reshape(rows, vocab)


def _reference_loss(base, delta, targets, weights, lambda_base,
                    suffix_start, block_size):
    # This is the actual PyTorch fallback used by DFlashModel._ce_per_token:
    # BF16 logits go straight into F.cross_entropy, with no explicit upcast.
    corrected = _compose_correction(base, delta, suffix_start, block_size)
    corrected_ce = F.cross_entropy(corrected, targets, reduction="none")
    base_ce = F.cross_entropy(base, targets, reduction="none")
    mixed = (1.0 - lambda_base) * corrected_ce + lambda_base * base_ce
    return (mixed * weights).sum()


def _oracle_loss(base, delta, targets, weights, lambda_base,
                 suffix_start, block_size):
    # Numerical oracle only: FP32 log-softmax, matching the fused kernel's
    # internal accumulation rather than the BF16 fallback's output precision.
    corrected = _compose_correction(base, delta, suffix_start, block_size)
    corrected_ce = F.cross_entropy(corrected.float(), targets, reduction="none")
    base_ce = F.cross_entropy(base.float(), targets, reduction="none")
    mixed = (1.0 - lambda_base) * corrected_ce + lambda_base * base_ce
    return (mixed * weights).sum()


def _fused_loss(base, delta, targets, weights, lambda_base,
                suffix_start, block_size):
    corrected = _compose_correction(base, delta, suffix_start, block_size)
    corrected_ce, _ = ce_from_logits(corrected, targets)
    base_ce, _ = ce_from_logits(base, targets)
    mixed = (1.0 - lambda_base) * corrected_ce + lambda_base * base_ce
    return (mixed * weights).sum()


def _parts_loss(base, delta, targets, weights, lambda_base,
                suffix_start, block_size):
    base_ce, _, corrected_ce, _ = parts_ce_from_logits(
        base, delta, targets,
        suffix_start=suffix_start, block_size=block_size,
    )
    mixed = (1.0 - lambda_base) * corrected_ce + lambda_base * base_ce
    return (mixed * weights).sum()


def _run_cell(name, args, inputs, loss_fn):
    base, delta, targets, weights = inputs
    base = base.detach().clone().requires_grad_(True)
    delta = delta.detach().clone().requires_grad_(True)

    def step():
        base.grad = None
        delta.grad = None
        loss = loss_fn(base, delta, targets, weights, args.lambda_base,
                       args.suffix_start, args.block_size)
        loss.backward()
        return loss.detach()

    for _ in range(args.warmup):
        step()
    torch.cuda.synchronize()
    # Warmup leaves gradients that the measured steps release and recreate;
    # exclude them from the baseline.
    base.grad = None
    delta.grad = None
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

    # Capture the peak before the FP32 gradient-norm diagnostics allocate
    # conversion and square temporaries.
    torch.cuda.synchronize()
    peak_extra = torch.cuda.max_memory_allocated() - baseline
    grad_norm = math.sqrt(
        float(base.grad.float().pow(2).sum())
        + float(delta.grad.float().pow(2).sum())
    )
    return {
        "cell": name,
        "timing": _summary(times),
        "peak_extra_bytes": int(peak_extra),
        "fingerprint": {
            "loss": float(last_loss),
            "grad_norm": grad_norm,
        },
    }


def _relative_gradient_error(args, inputs):
    base, delta, targets, weights = inputs
    oracle_base = base.detach().clone().requires_grad_(True)
    oracle_delta = delta.detach().clone().requires_grad_(True)
    oracle_loss = _oracle_loss(
        oracle_base, oracle_delta, targets, weights, args.lambda_base,
        args.suffix_start, args.block_size)
    oracle_loss.backward()
    oracle_base_grad = oracle_base.grad.detach().float().clone()
    oracle_delta_grad = oracle_delta.grad.detach().float().clone()
    del oracle_base, oracle_delta, oracle_loss

    parts_base = base.detach().clone().requires_grad_(True)
    parts_delta = delta.detach().clone().requires_grad_(True)
    parts_loss = _parts_loss(
        parts_base, parts_delta, targets, weights, args.lambda_base,
        args.suffix_start, args.block_size)
    parts_loss.backward()
    base_error = (
        (parts_base.grad.float() - oracle_base_grad).norm()
        / oracle_base_grad.norm().clamp_min(1e-12)
    )
    delta_error = (
        (parts_delta.grad.float() - oracle_delta_grad).norm()
        / oracle_delta_grad.norm().clamp_min(1e-12)
    )
    del parts_base, parts_delta, parts_loss
    torch.cuda.empty_cache()
    return float(base_error), float(delta_error)


def main():
    args = _arguments()
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required")
    inputs = _make_inputs(args)
    base, delta, targets, _ = inputs
    if not use_fused_ce(base, targets):
        raise SystemExit("fused CE is not supported on this device/input")
    if not use_parts_ce(
        base, delta, targets,
        suffix_start=args.suffix_start, block_size=args.block_size,
    ):
        raise SystemExit("parts fused CE is not supported on this device/input")

    results = []
    for name, loss_fn in (
        ("reference", _reference_loss),
        ("oracle", _oracle_loss),
        ("fused", _fused_loss),
        ("parts", _parts_loss),
    ):
        torch.cuda.empty_cache()
        results.append(_run_cell(name, args, inputs, loss_fn))
        torch.cuda.synchronize()

    # Elementwise gradient parity, outside the timed and peak-memory windows.
    torch.cuda.empty_cache()
    parts_base_grad_rel, parts_delta_grad_rel = _relative_gradient_error(args, inputs)

    by_cell = {result["cell"]: result for result in results}
    reference = by_cell["reference"]
    oracle = by_cell["oracle"]
    fused = by_cell["fused"]
    parts = by_cell["parts"]

    def _rel(actual, expected):
        return abs(actual - expected) / max(abs(expected), 1e-12)

    fused_loss_rel = _rel(
        fused["fingerprint"]["loss"], oracle["fingerprint"]["loss"])
    fused_grad_rel = _rel(
        fused["fingerprint"]["grad_norm"], oracle["fingerprint"]["grad_norm"])
    parts_loss_rel = _rel(
        parts["fingerprint"]["loss"], oracle["fingerprint"]["loss"])
    parts_grad_rel = _rel(
        parts["fingerprint"]["grad_norm"], oracle["fingerprint"]["grad_norm"])
    reference_loss_rel = _rel(
        reference["fingerprint"]["loss"], oracle["fingerprint"]["loss"])
    reference_grad_rel = _rel(
        reference["fingerprint"]["grad_norm"], oracle["fingerprint"]["grad_norm"])
    saving_ms = reference["timing"]["median_ms"] - parts["timing"]["median_ms"]
    report = {
        "script": "tools/performance/bench_domino_loss.py",
        "scope": "Domino two-branch CE epilogue forward+backward on synthetic "
                 "Qwen3-8B-shaped logits (BF16 fallback, FP32 oracle, "
                 "materialized corrected logits, fused parts epilogue); no "
                 "Draft/Target forward, transport, optimizer, convergence, "
                 "acceptance or serving claims",
        "config": {
            "rows": args.rows,
            "vocab": args.vocab,
            "block_size": args.block_size,
            "suffix_start": args.suffix_start,
            "lambda_base": args.lambda_base,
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
        "results": results,
        "derived": {
            "saving_ms": saving_ms,
            "speedup": reference["timing"]["median_ms"] / parts["timing"]["median_ms"],
            "fused_speedup": (
                reference["timing"]["median_ms"] / fused["timing"]["median_ms"]
            ),
            "parts_vs_fused_speedup": (
                fused["timing"]["median_ms"] / parts["timing"]["median_ms"]
            ),
            "fused_vs_oracle_loss_rel_delta": fused_loss_rel,
            "fused_vs_oracle_grad_norm_rel_delta": fused_grad_rel,
            "parts_vs_oracle_loss_rel_delta": parts_loss_rel,
            "parts_vs_oracle_grad_norm_rel_delta": parts_grad_rel,
            "parts_vs_oracle_base_grad_rel_l2": parts_base_grad_rel,
            "parts_vs_oracle_delta_grad_rel_l2": parts_delta_grad_rel,
            "reference_vs_oracle_loss_rel_delta": reference_loss_rel,
            "reference_vs_oracle_grad_norm_rel_delta": reference_grad_rel,
        },
        "parity_tolerance": _PARITY_TOL,
        "gradient_parity_tolerance": _GRAD_PARITY_TOL,
    }
    text = json.dumps(report, indent=2, sort_keys=True)
    print(text)
    with open(args.out, "w", encoding="utf-8") as handle:
        handle.write(text + "\n")
    if not (
        fused_loss_rel <= _PARITY_TOL
        and fused_grad_rel <= _PARITY_TOL
        and parts_loss_rel <= _PARITY_TOL
        and parts_base_grad_rel <= _GRAD_PARITY_TOL
        and parts_delta_grad_rel <= _GRAD_PARITY_TOL
    ):
        raise SystemExit(
            f"fused/parts loss or elementwise gradient relative-L2 diverged from "
            f"the FP32 oracle beyond the documented tolerances; the timings in "
            f"{args.out} do not describe the same objective"
        )


if __name__ == "__main__":
    main()
