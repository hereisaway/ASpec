# Copyright 2026 Ant Group Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Native MTP cross-entropy epilogue benchmark on one CUDA device.

Measures a single 128-row MTP loss chunk (LM head projection + CE + argmax)
with the PyTorch reference and the fused ``medusa_head_ce`` epilogue. It does
not run the Draft backbone, Target features, transport or an optimizer step.
The run fails if the fused loss or elementwise feature-gradient relative-L2
diverges from the reference, so the timings always describe the same objective.
Gradient agreement is checked in an untimed pass outside the peak-memory window.
With ``--checkpoint`` both loss functions are wrapped in non-reentrant
activation checkpointing, matching the MTP training path.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from aspec.models.ops.medusa_ce import medusa_head_ce, use_fused_medusa_ce

_PARITY_TOL = 1e-2
_GRAD_PARITY_TOL = 1e-2


def _summary(values):
    return {
        "median_ms": statistics.median(values),
        "min_ms": min(values),
        "max_ms": max(values),
        "samples": len(values),
    }


def _arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, default=128)
    parser.add_argument("--hidden", type=int, default=4096)
    parser.add_argument("--vocab", type=int, default=151936)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--iters", type=int, default=20)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default="mtp_ce_bench.json")
    parser.add_argument(
        "--checkpoint", action="store_true",
        help="wrap both loss functions in non-reentrant activation checkpointing",
    )
    args = parser.parse_args()
    if min(args.rows, args.hidden, args.vocab, args.warmup, args.iters) <= 0:
        parser.error("rows/hidden/vocab/warmup/iters must be positive")
    return args


def _make_inputs(args):
    generator = torch.Generator(device="cuda").manual_seed(args.seed)
    features = torch.randn(args.rows, args.hidden, device="cuda",
                           dtype=torch.bfloat16, generator=generator)
    weight = torch.randn(args.vocab, args.hidden, device="cuda",
                         dtype=torch.bfloat16, generator=generator)
    targets = torch.randint(0, args.vocab, (args.rows,), device="cuda",
                            generator=generator)
    return features, weight, targets


def _reference_loss(features, weight, targets):
    logits = F.linear(features, weight)
    return (F.cross_entropy(logits.float(), targets, reduction="sum"),
            (logits.argmax(-1) == targets).float().sum())


def _fused_loss(features, weight, targets):
    nll, hits = medusa_head_ce(features, weight, targets)
    return nll.sum(), hits.sum()


def _checkpointed_loss(loss_fn, features, weight, targets):
    def chunk(value):
        return loss_fn(value, weight, targets)

    return checkpoint(chunk, features, use_reentrant=False)


def _run_cell(name, args, inputs, loss_fn):
    features, weight, targets = inputs
    features = features.detach().clone().requires_grad_(True)

    def step():
        features.grad = None
        if args.checkpoint:
            loss, hits = _checkpointed_loss(loss_fn, features, weight, targets)
        else:
            loss, hits = loss_fn(features, weight, targets)
        loss.backward()
        return loss.detach(), hits.detach()

    for _ in range(args.warmup):
        step()
    torch.cuda.synchronize()
    features.grad = None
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
    grad_norm = math.sqrt(float(features.grad.float().pow(2).sum()))
    return {
        "cell": name,
        "timing": _summary(times),
        "peak_extra_bytes": int(peak_extra),
        "fingerprint": {"loss": float(last[0]), "hits": float(last[1]),
                        "grad_norm": grad_norm},
    }


def _gradient_parity(inputs, checkpointed=False):
    """Untimed relative-L2 error between reference and fused feature grads."""
    features, weight, targets = inputs
    reference = features.detach().clone().requires_grad_(True)
    if checkpointed:
        reference_loss, _ = _checkpointed_loss(
            _reference_loss, reference, weight, targets)
    else:
        reference_loss, _ = _reference_loss(reference, weight, targets)
    reference_loss.backward()
    reference_grad = reference.grad.detach().float().clone()
    del reference, reference_loss

    fused = features.detach().clone().requires_grad_(True)
    if checkpointed:
        fused_loss, _ = _checkpointed_loss(
            _fused_loss, fused, weight, targets)
    else:
        fused_loss, _ = _fused_loss(fused, weight, targets)
    fused_loss.backward()
    error = ((fused.grad.float() - reference_grad).norm()
             / reference_grad.norm().clamp_min(1e-12))
    del fused, fused_loss
    torch.cuda.empty_cache()
    return float(error)


def main():
    args = _arguments()
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required")
    inputs = _make_inputs(args)
    if not use_fused_medusa_ce(inputs[0], inputs[1], num_rows=args.rows):
        raise SystemExit("fused MTP CE is not supported on this device/input")

    results = []
    for name, loss_fn in (("reference", _reference_loss), ("fused", _fused_loss)):
        torch.cuda.empty_cache()
        results.append(_run_cell(name, args, inputs, loss_fn))
        torch.cuda.synchronize()

    # Untimed gradient agreement, outside the timed and peak-memory windows.
    torch.cuda.empty_cache()
    grad_rel_l2 = _gradient_parity(inputs, checkpointed=args.checkpoint)

    reference, fused = results
    loss_rel = abs(fused["fingerprint"]["loss"] - reference["fingerprint"]["loss"]) / max(
        abs(reference["fingerprint"]["loss"]), 1e-12)
    grad_rel = abs(fused["fingerprint"]["grad_norm"] - reference["fingerprint"]["grad_norm"]) / max(
        abs(reference["fingerprint"]["grad_norm"]), 1e-12)
    report = {
        "script": "tools/performance/bench_mtp_ce.py",
        "scope": "one 128-row MTP loss chunk on synthetic BF16 logits; no Draft "
                 "backbone, Target features, transport, optimizer, convergence, "
                 "acceptance or serving claims",
        "config": {"rows": args.rows, "hidden": args.hidden, "vocab": args.vocab,
                   "warmup": args.warmup, "iters": args.iters, "seed": args.seed,
                   "checkpoint": bool(args.checkpoint)},
        "hardware": {"device": torch.cuda.get_device_name(0),
                     "capability": list(torch.cuda.get_device_capability(0))},
        "software": {"torch": torch.__version__, "cuda": torch.version.cuda,
                     "python": sys.version.split()[0]},
        "results": results,
        "derived": {
            "speedup": reference["timing"]["median_ms"] / fused["timing"]["median_ms"],
            "saving_bytes": reference["peak_extra_bytes"] - fused["peak_extra_bytes"],
            "loss_rel_delta": loss_rel,
            "grad_norm_rel_delta": grad_rel,
            "feature_grad_rel_l2": grad_rel_l2,
        },
        "parity_tolerance": _PARITY_TOL,
        "gradient_parity_tolerance": _GRAD_PARITY_TOL,
    }
    text = json.dumps(report, indent=2, sort_keys=True)
    print(text)
    with open(args.out, "w", encoding="utf-8") as handle:
        handle.write(text + "\n")
    if not (
        loss_rel <= _PARITY_TOL
        and grad_rel <= _PARITY_TOL
        and grad_rel_l2 <= _GRAD_PARITY_TOL
    ):
        raise SystemExit(
            f"fused loss/gradient diverged from the reference beyond the "
            f"documented tolerances; the timings in {args.out} do not describe "
            f"the same objective")


if __name__ == "__main__":
    main()
