# Copyright 2026 Ant Group Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Native MTP selected-token CE benchmark: 128-row loop versus one call.

Runs the real ``MTPModel`` loss helpers on one depth's selected BF16 features
and frozen LM head. The legacy cell loops ``selected.split(128)`` with a
checkpoint per chunk (P1); the selected cell calls the fused epilogue once
over all selected rows with its internal row-chunk and save-logits budget (P2).
It does not run the Draft backbone, Target features, transport, optimizer,
convergence, acceptance or serving claims. Loss and full feature-gradient
parity are checked, so both timings describe the same objective.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from types import SimpleNamespace

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from aspec.models.mtp import MTPModel
from aspec.models.ops.medusa_ce import use_fused_medusa_ce

_PARITY_TOL = 1e-2


class _Draft(nn.Module):
    def __init__(self, hidden, vocab):
        super().__init__()
        self.config = SimpleNamespace(num_hidden_layers=1)
        self.lm_head = nn.Linear(hidden, vocab, bias=False)


def _summary(values):
    return {
        "median_ms": statistics.median(values),
        "min_ms": min(values),
        "max_ms": max(values),
        "samples": len(values),
    }


def _arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, default=1920)
    parser.add_argument("--hidden", type=int, default=4096)
    parser.add_argument("--vocab", type=int, default=151936)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--iters", type=int, default=10)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default="mtp_loss_bench.json")
    args = parser.parse_args()
    if min(args.rows, args.hidden, args.vocab, args.warmup, args.iters) <= 0:
        parser.error("rows/hidden/vocab/warmup/iters must be positive")
    return args


def _make_inputs(args):
    generator = torch.Generator(device="cuda").manual_seed(args.seed)
    draft = _Draft(args.hidden, args.vocab)
    draft.lm_head.weight.requires_grad_(False)
    wrapper = MTPModel(draft, length=1).to(device="cuda", dtype=torch.bfloat16).train()
    features = torch.randn(args.rows, args.hidden, device="cuda",
                           dtype=torch.bfloat16, generator=generator)
    targets = torch.randint(0, args.vocab, (args.rows,), device="cuda",
                            generator=generator)
    if not use_fused_medusa_ce(features, wrapper.draft_model.lm_head.weight,
                               num_rows=args.rows):
        raise SystemExit("fused MTP CE is not supported on this device/input")
    return wrapper, features, targets


def _legacy_chunked_loss(wrapper, features, targets):
    total = features.new_zeros((), dtype=torch.float32)
    hits = features.new_zeros((), dtype=torch.float32)
    for start in range(0, features.shape[0], 128):
        chunk_features = features[start:start + 128]
        chunk_targets = targets[start:start + 128]
        if torch.is_grad_enabled():
            loss, chunk_hits = checkpoint(
                wrapper._mtp_loss_chunk, chunk_features, chunk_targets,
                use_reentrant=False)
        else:
            loss, chunk_hits = wrapper._mtp_loss_chunk(chunk_features, chunk_targets)
        total = total + loss
        hits = hits + chunk_hits.detach()
    return total, hits


def _selected_loss(wrapper, features, targets):
    if torch.is_grad_enabled():
        return checkpoint(wrapper._mtp_selected_loss, features, targets,
                          use_reentrant=False)
    return wrapper._mtp_selected_loss(features, targets)


def _run_cell(name, args, wrapper, inputs, loss_fn):
    features, targets = inputs
    features = features.detach().clone().requires_grad_(True)

    def step():
        features.grad = None
        loss, hits = loss_fn(wrapper, features, targets)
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
    grad = features.grad.detach().clone()
    return {
        "cell": name,
        "timing": _summary(times),
        "peak_extra_bytes": int(peak_extra),
        "fingerprint": {
            "loss": float(last[0]),
            "hits": float(last[1]),
            "grad_norm": math.sqrt(float(grad.float().pow(2).sum())),
        },
        "grad": grad,
    }


def main():
    args = _arguments()
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required")
    wrapper, features, targets = _make_inputs(args)
    inputs = (features, targets)
    results = []
    for name, loss_fn in (
        ("chunked_128", _legacy_chunked_loss),
        ("selected_once", _selected_loss),
    ):
        torch.cuda.empty_cache()
        results.append(_run_cell(name, args, wrapper, inputs, loss_fn))
        torch.cuda.synchronize()

    legacy, selected = results
    legacy_grad = legacy.pop("grad")
    selected_grad = selected.pop("grad")
    grad_rel_l2 = float(
        (selected_grad.float() - legacy_grad.float()).norm()
        / legacy_grad.float().norm().clamp_min(1e-12)
    )
    loss_rel = abs(
        selected["fingerprint"]["loss"] - legacy["fingerprint"]["loss"]
    ) / max(abs(legacy["fingerprint"]["loss"]), 1e-12)
    report = {
        "script": "tools/performance/bench_mtp_loss.py",
        "scope": "one depth's selected MTP rows and frozen BF16 LM head on one "
                 "CUDA device; no Draft backbone, Target features, transport, "
                 "optimizer, convergence, acceptance or serving claims",
        "config": {
            "rows": args.rows, "hidden": args.hidden, "vocab": args.vocab,
            "warmup": args.warmup, "iters": args.iters, "seed": args.seed,
        },
        "hardware": {
            "device": torch.cuda.get_device_name(0),
            "capability": list(torch.cuda.get_device_capability(0)),
        },
        "software": {
            "torch": torch.__version__, "cuda": torch.version.cuda,
            "python": sys.version.split()[0],
        },
        "results": results,
        "derived": {
            "speedup": (
                legacy["timing"]["median_ms"] / selected["timing"]["median_ms"]
            ),
            "saving_ms": (
                legacy["timing"]["median_ms"] - selected["timing"]["median_ms"]
            ),
            "peak_extra_delta_bytes": (
                selected["peak_extra_bytes"] - legacy["peak_extra_bytes"]
            ),
            "loss_rel_delta": loss_rel,
            "feature_grad_rel_l2": grad_rel_l2,
        },
        "parity_tolerance": _PARITY_TOL,
    }
    text = json.dumps(report, indent=2, sort_keys=True)
    print(text)
    with open(args.out, "w", encoding="utf-8") as handle:
        handle.write(text + "\n")
    if loss_rel > _PARITY_TOL or grad_rel_l2 > _PARITY_TOL:
        raise SystemExit(
            f"selected loss or gradient diverged beyond tolerance; the timings "
            f"in {args.out} do not describe the same objective"
        )


if __name__ == "__main__":
    main()
