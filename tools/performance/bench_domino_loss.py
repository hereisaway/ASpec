# Copyright 2026 Ant Group Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Domino CE epilogue benchmark on synthetic Qwen3-8B-shaped logits.

This isolates the two full-vocabulary cross-entropy branches of one Domino
training step.  It does not run the Draft backbone, Target inference, transport,
an optimizer, convergence, acceptance or serving throughput.  The reference is
Torch's BF16 ``F.cross_entropy`` over the same logits; the fused cell is the
tiled ``ce_from_logits`` epilogue.

The run fails when the fused loss or gradient fingerprint moves away from the
reference, so the timings always describe the same objective.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys

import torch
import torch.nn.functional as F

from aspec.models.ops.fused_ce import ce_from_logits, use_fused_ce

_PARITY_TOL = 1e-3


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
    parser.add_argument("--lambda-base", type=float, default=0.3)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--iters", type=int, default=20)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default="domino_loss_bench.json")
    args = parser.parse_args()
    for name in ("rows", "vocab", "warmup", "iters"):
        if getattr(args, name) <= 0:
            parser.error(f"{name} must be positive")
    if not 0.0 <= args.lambda_base <= 1.0:
        parser.error("lambda-base must be in [0, 1]")
    return args


def _make_inputs(args):
    generator = torch.Generator(device="cuda").manual_seed(args.seed)
    base = torch.randn(args.rows, args.vocab, device="cuda",
                       dtype=torch.bfloat16, generator=generator)
    corrected = torch.randn(args.rows, args.vocab, device="cuda",
                            dtype=torch.bfloat16, generator=generator)
    targets = torch.randint(0, args.vocab, (args.rows,), device="cuda",
                            generator=generator)
    weights = torch.rand(args.rows, device="cuda", dtype=torch.float32,
                         generator=generator) + 0.5
    return base, corrected, targets, weights


def _reference_loss(base, corrected, targets, weights, lambda_base):
    corrected_ce = F.cross_entropy(corrected.float(), targets, reduction="none")
    base_ce = F.cross_entropy(base.float(), targets, reduction="none")
    mixed = (1.0 - lambda_base) * corrected_ce + lambda_base * base_ce
    return (mixed * weights).sum()


def _fused_loss(base, corrected, targets, weights, lambda_base):
    corrected_ce, _ = ce_from_logits(corrected, targets)
    base_ce, _ = ce_from_logits(base, targets)
    mixed = (1.0 - lambda_base) * corrected_ce + lambda_base * base_ce
    return (mixed * weights).sum()


def _run_cell(name, args, inputs, fused):
    base, corrected, targets, weights = inputs
    base = base.detach().clone().requires_grad_(True)
    corrected = corrected.detach().clone().requires_grad_(True)
    loss_fn = _fused_loss if fused else _reference_loss

    def step():
        base.grad = None
        corrected.grad = None
        loss = loss_fn(base, corrected, targets, weights, args.lambda_base)
        loss.backward()
        return loss.detach()

    for _ in range(args.warmup):
        step()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    baseline = torch.cuda.memory_allocated()

    times = []
    for _ in range(args.iters):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        step()
        end.record()
        end.synchronize()
        times.append(start.elapsed_time(end))

    loss = step()
    grad_norm = math.sqrt(
        float(base.grad.float().pow(2).sum())
        + float(corrected.grad.float().pow(2).sum())
    )
    peak_extra = torch.cuda.max_memory_allocated() - baseline
    return {
        "cell": name,
        "timing": _summary(times),
        "peak_extra_bytes": int(peak_extra),
        "fingerprint": {
            "loss": float(loss),
            "grad_norm": grad_norm,
        },
    }


def main():
    args = _arguments()
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required")
    inputs = _make_inputs(args)
    if not use_fused_ce(inputs[0], inputs[2]):
        raise SystemExit("fused CE is not supported on this device/input")

    results = []
    for name, fused in (("reference", False), ("fused", True)):
        torch.cuda.empty_cache()
        results.append(_run_cell(name, args, inputs, fused))
        torch.cuda.synchronize()

    by_cell = {result["cell"]: result for result in results}
    reference = by_cell["reference"]
    fused = by_cell["fused"]
    loss_delta = abs(fused["fingerprint"]["loss"] - reference["fingerprint"]["loss"])
    loss_rel = loss_delta / max(abs(reference["fingerprint"]["loss"]), 1e-12)
    grad_delta = abs(fused["fingerprint"]["grad_norm"] - reference["fingerprint"]["grad_norm"])
    grad_rel = grad_delta / max(reference["fingerprint"]["grad_norm"], 1e-12)
    saving_ms = reference["timing"]["median_ms"] - fused["timing"]["median_ms"]
    report = {
        "script": "tools/performance/bench_domino_loss.py",
        "scope": "Domino two-branch CE epilogue forward+backward on synthetic "
                 "Qwen3-8B-shaped logits; no Draft/Target forward, transport, "
                 "optimizer, convergence, acceptance or serving claims",
        "config": {
            "rows": args.rows,
            "vocab": args.vocab,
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
            "speedup": reference["timing"]["median_ms"] / fused["timing"]["median_ms"],
            "loss_abs_delta": loss_delta,
            "loss_rel_delta": loss_rel,
            "grad_norm_abs_delta": grad_delta,
            "grad_norm_rel_delta": grad_rel,
        },
        "parity_tolerance": _PARITY_TOL,
    }
    text = json.dumps(report, indent=2, sort_keys=True)
    print(text)
    with open(args.out, "w", encoding="utf-8") as handle:
        handle.write(text + "\n")
    if not (loss_rel <= _PARITY_TOL and grad_rel <= _PARITY_TOL):
        raise SystemExit(
            f"fused loss/gradient fingerprint diverged beyond {_PARITY_TOL:g}; "
            f"the timings in {args.out} do not describe the same objective"
        )


if __name__ == "__main__":
    main()
