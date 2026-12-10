# Copyright 2026 Ant Group Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""DSpine full-vocabulary L1 epilogue benchmark on synthetic logits.

This isolates the L1 term of one DSpine training step.  It does not run the
Draft backbone, Target inference, transport, an optimizer, convergence,
acceptance or serving throughput.  The reference is the PyTorch FP32 softmax
L1 over BF16 logits; the fused cell is ``tiled_l1_from_logits``.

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

from aspec.models.ops.loss import use_sm90_tiled_l1
from aspec.models.ops.tiled_l1 import tiled_l1_from_logits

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
    parser.add_argument("--blocks", type=int, default=128)
    parser.add_argument("--block-size", type=int, default=15)
    parser.add_argument("--vocab", type=int, default=151936)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--iters", type=int, default=20)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default="dspine_l1_bench.json")
    args = parser.parse_args()
    for name in ("blocks", "block_size", "vocab", "warmup", "iters"):
        if getattr(args, name) <= 0:
            parser.error(f"{name} must be positive")
    return args


def _make_inputs(args):
    generator = torch.Generator(device="cuda").manual_seed(args.seed)
    shape = (args.blocks, args.block_size, args.vocab)
    draft = torch.randn(shape, device="cuda", dtype=torch.bfloat16,
                        generator=generator)
    teacher = torch.randn(shape, device="cuda", dtype=torch.bfloat16,
                          generator=generator)
    weights = torch.rand(
        (args.blocks, args.block_size), device="cuda", dtype=torch.float32,
        generator=generator,
    ) + 0.5
    return draft, teacher, weights


def _reference_loss(draft, teacher, weights):
    draft_probs = torch.softmax(draft.float(), dim=-1)
    teacher_probs = torch.softmax(teacher.float(), dim=-1)
    return ((draft_probs - teacher_probs).abs().sum(-1) * weights).sum()


def _fused_loss(draft, teacher, weights):
    return (tiled_l1_from_logits(draft, teacher) * weights).sum()


def _gradient_fingerprint(loss_fn, inputs):
    """Untimed loss and full logits-gradient fingerprint."""
    draft, teacher, weights = inputs
    draft = draft.detach().clone().requires_grad_(True)
    loss = loss_fn(draft, teacher, weights)
    loss.backward()
    return loss.detach(), draft.grad.detach().clone()


def _run_cell(name, args, inputs, loss_fn):
    draft, teacher, weights = inputs
    draft = draft.detach().clone().requires_grad_(True)

    def step():
        draft.grad = None
        loss = loss_fn(draft, teacher, weights)
        loss.backward()
        return loss.detach()

    for _ in range(args.warmup):
        step()
    torch.cuda.synchronize()
    draft.grad = None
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
    grad_norm = math.sqrt(float(draft.grad.float().pow(2).sum()))
    return {
        "cell": name,
        "timing": _summary(times),
        "raw_ms": times,
        "peak_extra_bytes": int(peak_extra),
        "fingerprint": {"loss": float(last_loss), "grad_norm": grad_norm},
    }


def main():
    args = _arguments()
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required")
    inputs = _make_inputs(args)
    if not use_sm90_tiled_l1(inputs[0], inputs[1]):
        raise SystemExit("tiled L1 is not supported on this device/input")

    results = []
    for name, loss_fn in (("reference", _reference_loss), ("fused", _fused_loss)):
        torch.cuda.empty_cache()
        results.append(_run_cell(name, args, inputs, loss_fn))
        torch.cuda.synchronize()

    by_cell = {result["cell"]: result for result in results}
    reference = by_cell["reference"]
    fused = by_cell["fused"]
    reference_loss, reference_grad = _gradient_fingerprint(_reference_loss, inputs)
    fused_loss, fused_grad = _gradient_fingerprint(_fused_loss, inputs)
    loss_rel = abs(float(fused_loss) - float(reference_loss)) / max(
        abs(float(reference_loss)), 1e-12
    )
    grad_norm_rel = abs(
        float(fused_grad.float().norm()) - float(reference_grad.float().norm())
    ) / max(float(reference_grad.float().norm()), 1e-12)
    grad_l2_rel = float(
        (fused_grad.float() - reference_grad.float()).norm()
        / reference_grad.float().norm().clamp_min(1e-12)
    )
    saving_ms = reference["timing"]["median_ms"] - fused["timing"]["median_ms"]
    report = {
        "script": "tools/performance/bench_dspine_l1.py",
        "scope": "DSpine full-vocabulary L1 forward+backward on synthetic "
                 "Qwen3-8B-shaped logits; no Draft/Target forward, transport, "
                 "optimizer, convergence, acceptance or serving claims",
        "config": {
            "blocks": args.blocks,
            "block_size": args.block_size,
            "rows": args.blocks * args.block_size,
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
            "saving_ms": saving_ms,
            "speedup": reference["timing"]["median_ms"] / fused["timing"]["median_ms"],
            "loss_rel_delta": loss_rel,
            "grad_norm_rel_delta": grad_norm_rel,
            "grad_l2_rel_delta": grad_l2_rel,
        },
        "parity_tolerance": _PARITY_TOL,
    }
    text = json.dumps(report, indent=2, sort_keys=True)
    print(text)
    with open(args.out, "w", encoding="utf-8") as handle:
        handle.write(text + "\n")
    if not (loss_rel <= _PARITY_TOL and grad_l2_rel <= _PARITY_TOL):
        raise SystemExit(
            f"fused loss/full-gradient fingerprint diverged beyond {_PARITY_TOL:g}; "
            f"the timings in {args.out} do not describe the same objective"
        )


if __name__ == "__main__":
    main()
