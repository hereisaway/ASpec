# Copyright 2026 Ant Group Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""DSpine full-vocabulary CE epilogue benchmark on synthetic logits.

This isolates the backbone CE term of one DSpine training step. It does not
run the Draft backbone, Target inference, transport, an optimizer, convergence,
acceptance or serving throughput. The reference is PyTorch cross-entropy over
BF16 logits; the fused cell is ``ce_from_logits``.

The run fails when the fused loss or gradient fingerprint moves away from the
reference, so the timings always describe the same objective.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys

import torch
import torch.nn.functional as F

from aspec.models.ops.fused_ce import ce_from_logits, use_fused_ce

_LOSS_PARITY_TOL = 1e-3
_GRAD_PARITY_TOL = 2e-2
_HITS_PARITY_TOL = 1e-6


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
    parser.add_argument("--rows", type=int, default=1920)
    parser.add_argument("--vocab", type=int, default=151936)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--iters", type=int, default=20)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default="dspine_ce_bench.json")
    args = parser.parse_args()
    for name in ("rows", "vocab", "warmup", "iters"):
        if getattr(args, name) <= 0:
            parser.error(f"{name} must be positive")
    return args


def _make_inputs(args):
    generator = torch.Generator(device="cuda").manual_seed(args.seed)
    logits = torch.randn(args.rows, args.vocab, device="cuda",
                         dtype=torch.bfloat16, generator=generator)
    # Use the greedy prediction for two thirds of the rows and a different token
    # for the rest so the untimed hit-parity check is meaningful.
    targets = logits.argmax(-1).to(torch.int64)
    misses = torch.arange(args.rows, device="cuda") % 3 == 0
    targets = torch.where(misses, (targets + 1) % args.vocab, targets)
    weights = torch.rand(args.rows, device="cuda", generator=generator) + 0.5
    return logits, targets, weights


def _reference_loss(logits, targets, weights):
    nll = F.cross_entropy(logits, targets, reduction="none")
    hits = (logits.argmax(-1) == targets).float()
    return (nll * weights).sum(), (hits * weights).sum()


def _fused_loss(logits, targets, weights):
    nll, hits = ce_from_logits(logits, targets)
    return (nll * weights).sum(), (hits * weights).sum()


def _gradient_fingerprint(loss_fn, inputs):
    logits, targets, weights = inputs
    logits = logits.detach().clone().requires_grad_(True)
    loss, hits = loss_fn(logits, targets, weights)
    loss.backward()
    return loss.detach(), hits.detach(), logits.grad.detach().clone()


def _run_cell(name, args, inputs, loss_fn):
    logits, targets, weights = inputs
    logits = logits.detach().clone().requires_grad_(True)

    def step():
        logits.grad = None
        loss, hits = loss_fn(logits, targets, weights)
        loss.backward()
        return loss.detach(), hits.detach()

    for _ in range(args.warmup):
        step()
    torch.cuda.synchronize()
    logits.grad = None
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    baseline = torch.cuda.memory_allocated()

    times = []
    last = None
    for _ in range(args.iters):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        last = step()
        end.record()
        end.synchronize()
        times.append(start.elapsed_time(end))

    torch.cuda.synchronize()
    peak_extra = torch.cuda.max_memory_allocated() - baseline
    return {
        "cell": name,
        "timing": _summary(times),
        "peak_extra_bytes": int(peak_extra),
        "fingerprint": {"loss": float(last[0]), "hits": float(last[1])},
    }


def _relative_error(actual, expected):
    return float((actual.float() - expected.float()).norm()
                 / expected.float().norm().clamp_min(1e-12))


def main():
    args = _arguments()
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required")
    inputs = _make_inputs(args)
    logits, targets, _ = inputs
    if not use_fused_ce(logits, targets):
        raise SystemExit("fused CE is not supported on this device/input")

    results = []
    for name, loss_fn in (
        ("reference", _reference_loss),
        ("fused", _fused_loss),
    ):
        torch.cuda.empty_cache()
        results.append(_run_cell(name, args, inputs, loss_fn))
        torch.cuda.synchronize()

    torch.cuda.empty_cache()
    reference_loss, reference_hits, reference_grad = _gradient_fingerprint(
        _reference_loss, inputs)
    fused_loss, fused_hits, fused_grad = _gradient_fingerprint(
        _fused_loss, inputs)
    loss_rel = abs(float(fused_loss) - float(reference_loss)) / max(
        abs(float(reference_loss)), 1e-12)
    grad_rel = _relative_error(fused_grad, reference_grad)
    hits_rel = abs(float(fused_hits) - float(reference_hits)) / max(
        abs(float(reference_hits)), 1e-12)

    by_cell = {result["cell"]: result for result in results}
    reference = by_cell["reference"]
    fused = by_cell["fused"]
    report = {
        "script": "tools/performance/bench_dspine_ce.py",
        "scope": "DSpine full-vocabulary CE epilogue forward+backward on "
                 "synthetic BF16 logits; no Draft backbone, Target inference, "
                 "transport, optimizer, convergence, acceptance or serving claims",
        "config": {
            "rows": args.rows,
            "vocab": args.vocab,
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
            "speedup": reference["timing"]["median_ms"] / fused["timing"]["median_ms"],
            "saving_ms": reference["timing"]["median_ms"] - fused["timing"]["median_ms"],
            "peak_saving_bytes": (
                reference["peak_extra_bytes"] - fused["peak_extra_bytes"]
            ),
            "loss_rel_delta": loss_rel,
            "grad_l2_rel_delta": grad_rel,
            "hits_rel_delta": hits_rel,
        },
        "loss_parity_tolerance": _LOSS_PARITY_TOL,
        "gradient_parity_tolerance": _GRAD_PARITY_TOL,
        "hits_parity_tolerance": _HITS_PARITY_TOL,
    }
    text = json.dumps(report, indent=2, sort_keys=True)
    print(text)
    with open(args.out, "w", encoding="utf-8") as handle:
        handle.write(text + "\n")
    if not (
        loss_rel <= _LOSS_PARITY_TOL
        and grad_rel <= _GRAD_PARITY_TOL
        and hits_rel <= _HITS_PARITY_TOL
    ):
        raise SystemExit(
            f"fused CE loss/gradient/hits diverged beyond the documented "
            f"tolerances; the timings in {args.out} do not describe the same "
            f"objective"
        )


if __name__ == "__main__":
    main()
