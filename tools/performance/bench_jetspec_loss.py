# Copyright 2026 Ant Group Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Single-GPU JetSpec Draft loss-side attribution benchmark.

This isolates the loss-side pieces of one JetSpec training step so a fused
epilogue decision can be made from measured shares, not guesses.  It does not
run Target inference, transport, orchestration, an optimizer or convergence.

Cells (all CUDA BF16, synthetic but Qwen3-8B shaped inputs):

- ``draft``: the real five-layer ``JetSpecDraftModel`` forward+backward on
  block-causal FlexAttention inputs (context projection, dual-source KV and all
  decoder layers).
- ``draft_logits``: the frozen Target LM-head projection of every Draft block
  slot, forward+backward with respect to the Draft hidden states.
- ``teacher_gemm``: two frozen Target LM-head projections over the active rows,
  matching the KL forward projection plus its backward recomputation.
- ``kl``: the shipped ``_ChunkedForwardKL`` autograd function over the active
  rows (teacher GEMM inside, teacher logits recomputed in backward).
- ``kl_retained``: the same PyTorch epilogue with teacher logits retained
  within the 4 GiB budget, so backward skips the frozen teacher projection.
- ``kl_fused``: the tiled Triton FP32 forward-KL epilogue with recompute.
- ``kl_fused_retained``: the tiled epilogue with retained teacher logits.
- ``kl_epilogue``: script-only attribution cell that precomputes teacher logits
  and measures only the FP32 softmax/KL elementwise forward and backward.

``kl - kl_epilogue`` estimates the teacher GEMM share inside the KL path and
should agree with ``teacher_gemm``; the losses/gradients of ``kl`` and
``kl_epilogue`` are reported for parity.  ``kl_epilogue`` is a diagnostic, not
a shipped loss path.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys

import torch
import torch.nn.functional as F
from torch.autograd import Function
from torch.nn.attention.flex_attention import create_block_mask

from aspec.models.dflash import _create_dflash_mask_mod
from aspec.models.draft.jetspec import JetSpecConfig, JetSpecDraftModel
from aspec.models.jetspec import _ChunkedForwardKL
from aspec.models.ops.jetspec_kl import use_fused_jetspec_kl

_CELLS = ("draft", "draft_logits", "teacher_gemm", "kl", "kl_retained",
          "kl_fused", "kl_fused_retained", "kl_epilogue")

# A faster cell is only a speedup while it keeps the objective, so the run fails
# when a cell's loss or gradient fingerprint moves away from the reference cell.
_PARITY_TOL = 1e-3


class _ElementwiseKL(Function):
    """Forward KL over precomputed logits: no teacher GEMM, no saved probs."""

    @staticmethod
    def forward(ctx, draft_logits, target_logits, temperature, chunk_rows):
        rows = draft_logits.shape[0]
        kl = torch.zeros(rows, dtype=torch.float32, device=draft_logits.device)
        for start in range(0, rows, chunk_rows):
            stop = min(start + chunk_rows, rows)
            log_p = F.log_softmax(target_logits[start:stop].float() / temperature, dim=-1)
            log_q = F.log_softmax(draft_logits[start:stop].float() / temperature, dim=-1)
            chunk = F.kl_div(log_q, log_p, reduction="none", log_target=True).sum(-1)
            kl[start:stop] = chunk * (temperature * temperature)
        ctx.save_for_backward(draft_logits, target_logits)
        ctx.temperature = temperature
        ctx.chunk_rows = chunk_rows
        return kl

    @staticmethod
    def backward(ctx, grad_kl):
        draft_logits, target_logits = ctx.saved_tensors
        temperature = ctx.temperature
        gradient = torch.zeros_like(draft_logits)
        for start in range(0, draft_logits.shape[0], ctx.chunk_rows):
            stop = min(start + ctx.chunk_rows, draft_logits.shape[0])
            p = F.softmax(target_logits[start:stop].float() / temperature, dim=-1)
            q = F.softmax(draft_logits[start:stop].float() / temperature, dim=-1)
            scale = grad_kl[start:stop].float().unsqueeze(-1)
            gradient[start:stop] = ((q - p) * temperature * scale).to(gradient.dtype)
        return gradient, None, None, None


def _percentile(values, fraction):
    ordered = sorted(values)
    position = (len(ordered) - 1) * fraction
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    if lower == upper:
        return ordered[lower]
    return ordered[lower] * (upper - position) + ordered[upper] * (position - lower)


def _summary(values):
    return {
        "median_ms": statistics.median(values),
        "mean_ms": statistics.fmean(values),
        "p10_ms": _percentile(values, 0.10),
        "p90_ms": _percentile(values, 0.90),
        "min_ms": min(values),
        "max_ms": max(values),
        "samples": len(values),
    }


def _arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cells", default=",".join(_CELLS))
    parser.add_argument("--hidden", type=int, default=4096)
    parser.add_argument("--intermediate", type=int, default=12288)
    parser.add_argument("--vocab", type=int, default=151936)
    parser.add_argument("--layers", type=int, default=5)
    parser.add_argument("--q-heads", type=int, default=32)
    parser.add_argument("--kv-heads", type=int, default=8)
    parser.add_argument("--head-dim", type=int, default=128)
    parser.add_argument("--target-layers", type=int, default=5)
    parser.add_argument("--block", type=int, default=16)
    parser.add_argument("--anchors", type=int, default=128)
    parser.add_argument("--ctx-len", type=int, default=4096)
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--row-chunk", type=int, default=256)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--iters", type=int, default=20)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default="jetspec_loss_bench.json")
    args = parser.parse_args()
    args.cells = [cell.strip() for cell in args.cells.split(",") if cell.strip()]
    unknown = [cell for cell in args.cells if cell not in _CELLS]
    if unknown:
        parser.error(f"unknown cells: {unknown}; expected a subset of {list(_CELLS)}")
    if not args.cells:
        parser.error("at least one cell is required")
    positive = ("hidden", "intermediate", "vocab", "layers", "q_heads", "kv_heads",
                "head_dim", "target_layers", "block", "anchors", "ctx_len", "batch",
                "row_chunk", "warmup", "iters")
    if any(getattr(args, name) <= 0 for name in positive):
        parser.error("dimensions, warmup and iters must be positive")
    if args.hidden != args.q_heads * args.head_dim:
        parser.error("hidden must equal q-heads * head-dim")
    if args.q_heads % args.kv_heads:
        parser.error("q-heads must be divisible by kv-heads")
    if args.block < 2:
        parser.error("block must be >= 2 so the anchor slot is excluded")
    if args.ctx_len <= args.block:
        parser.error("ctx-len must exceed block")
    return args


def _build_model(args):
    config = JetSpecConfig(
        hidden_size=args.hidden,
        intermediate_size=args.intermediate,
        num_hidden_layers=args.layers,
        num_attention_heads=args.q_heads,
        num_key_value_heads=args.kv_heads,
        vocab_size=args.vocab,
        max_position_embeddings=args.ctx_len + args.anchors * args.block,
        num_target_layers=args.target_layers,
        target_hidden_size=args.hidden,
        target_num_hidden_layers=36,
        target_layer_ids=[1 + 8 * i for i in range(args.target_layers)],
        mask_token_id=args.vocab - 1,
        block_size=args.block,
        is_causal=True,
    )
    model = JetSpecDraftModel(config).cuda().bfloat16()
    model.freeze_embedding()
    with torch.no_grad():
        for parameter in model.parameters():
            if parameter.requires_grad and parameter.dim() >= 2:
                torch.nn.init.normal_(parameter, std=0.02)
    return model


def _build_inputs(args):
    device = torch.device("cuda")
    dtype = torch.bfloat16
    generator = torch.Generator(device=device).manual_seed(args.seed)
    batch, ctx_len = args.batch, args.ctx_len
    draft_len = args.anchors * args.block
    rows = batch * draft_len
    active_rows = batch * args.anchors * (args.block - 1)
    hidden_states = [
        torch.randn(batch, ctx_len, args.hidden, device=device, dtype=dtype,
                    generator=generator)
        for _ in range(args.target_layers)
    ]
    noise = torch.randn(batch, draft_len, args.hidden, device=device, dtype=dtype,
                        generator=generator)
    context_position_ids = torch.arange(ctx_len, device=device).unsqueeze(0).expand(
        batch, -1).contiguous()
    anchors = torch.randint(0, ctx_len - args.block, (batch, args.anchors), device=device,
                            generator=generator)
    keep = torch.ones((batch, args.anchors), dtype=torch.bool, device=device)
    offsets = torch.arange(args.block, device=device).view(1, 1, -1)
    draft_position_ids = (anchors.unsqueeze(-1) + offsets).view(batch, -1)
    mask_mod = _create_dflash_mask_mod(
        anchor_positions=anchors,
        block_keep_mask=keep,
        ctx_len=ctx_len,
        block_size=args.block,
        is_causal=True,
    )
    # Built once, outside every measured window. The training path uses a
    # compiled builder; this attribution script avoids torch.compile because
    # the mask is not part of the loss-side cells.
    block_mask = create_block_mask(
        mask_mod,
        B=batch,
        H=None,
        Q_LEN=draft_len,
        KV_LEN=ctx_len + draft_len,
        device=device,
    )
    lm_head = torch.randn(args.vocab, args.hidden, device=device, dtype=dtype,
                          generator=generator)
    draft_logits = torch.randn(active_rows, args.vocab, device=device, dtype=dtype,
                               generator=generator).detach()
    teacher_hidden = torch.randn(active_rows, args.hidden, device=device, dtype=dtype,
                                 generator=generator)
    hidden_states_flat = torch.randn(rows, args.hidden, device=device, dtype=dtype,
                                     generator=generator)
    return {
        "rows": rows,
        "active_rows": active_rows,
        "hidden_states": hidden_states,
        "noise": noise,
        "context_position_ids": context_position_ids,
        "draft_position_ids": draft_position_ids,
        "block_mask": block_mask,
        "lm_head": lm_head,
        "draft_logits": draft_logits,
        "teacher_hidden": teacher_hidden,
        "hidden_states_flat": hidden_states_flat,
    }


def _grad_norm(parameters):
    total = 0.0
    elements = 0
    for parameter in parameters:
        if not parameter.requires_grad or parameter.grad is None:
            continue
        gradient = parameter.grad.detach().float()
        total += gradient.pow(2).sum().item()
        elements += gradient.numel()
    return math.sqrt(total), elements


def _measure(run, args, clear=None):
    for _ in range(args.warmup):
        run()
    if clear is not None:
        clear()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    peak_base = torch.cuda.memory_allocated()
    events = []
    for _ in range(args.iters):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        run()
        end.record()
        events.append((start, end))
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated() - peak_base
    times = [start.elapsed_time(end) for start, end in events]
    return _summary(times), peak


def _draft_cell(model, inputs, args):
    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]

    def run():
        for parameter in trainable:
            parameter.grad = None
        context_feature = model.extract_context_feature(inputs["hidden_states"])
        output = model(
            draft_input_ids=None,
            context_feature=context_feature,
            draft_position_ids=inputs["draft_position_ids"],
            context_position_ids=inputs["context_position_ids"],
            block_mask=inputs["block_mask"],
            noise_embedding=inputs["noise"],
        )
        output.float().sum().backward()

    timing, peak = _measure(
        run, args, clear=lambda: [setattr(p, "grad", None) for p in trainable]
    )
    run()
    torch.cuda.synchronize()
    norm, elements = _grad_norm(trainable)
    return {
        "cell": "draft",
        "timing": timing,
        "peak_extra_bytes": peak,
        "fingerprint": {
            "grad_norm": norm,
            "grad_numel": elements,
        },
    }


def _draft_logits_cell(inputs, args):
    weight = inputs["lm_head"]
    base = inputs["hidden_states_flat"]
    hidden = base.clone().detach().requires_grad_(True)

    def run():
        hidden.grad = None
        logits = F.linear(hidden, weight)
        logits.float().sum().backward()

    timing, peak = _measure(run, args, clear=lambda: setattr(hidden, "grad", None))
    run()
    torch.cuda.synchronize()
    return {
        "cell": "draft_logits",
        "timing": timing,
        "peak_extra_bytes": peak,
        "fingerprint": {
            "grad_norm": hidden.grad.detach().float().pow(2).sum().item() ** 0.5,
            "grad_numel": hidden.grad.numel(),
        },
    }


def _teacher_gemm_cell(inputs, args):
    weight = inputs["lm_head"]
    teacher = inputs["teacher_hidden"]
    accumulator = torch.zeros((), dtype=torch.float32, device=teacher.device)

    def run():
        # The KL forward projects the teacher rows once and its backward
        # recomputes the same frozen projection, so measure two passes.
        with torch.no_grad():
            accumulator.add_(F.linear(teacher, weight).float().sum())
            accumulator.add_(F.linear(teacher, weight).float().sum())

    timing, peak = _measure(run, args)
    with torch.no_grad():
        probe = F.linear(teacher, weight)
    return {
        "cell": "teacher_gemm",
        "timing": timing,
        "peak_extra_bytes": peak,
        "fingerprint": {"output_abs_sum": float(probe.float().abs().sum().item())},
    }


def _kl_cell(inputs, args, retain, fused, cell):
    weight = inputs["lm_head"]
    teacher = inputs["teacher_hidden"]
    base = inputs["draft_logits"]
    # The training step already holds the Draft logits, so the leaf lives
    # outside the measured window instead of being cloned per iteration.
    draft_logits = base.detach().clone().requires_grad_(True)
    active = torch.arange(inputs["active_rows"], device=base.device)

    def run():
        draft_logits.grad = None
        kl = _ChunkedForwardKL.apply(
            draft_logits, teacher, weight, args.temperature, args.row_chunk,
            active, retain, fused,
        )
        kl.sum().backward()
        return draft_logits.grad

    timing, peak = _measure(
        run, args, clear=lambda: setattr(draft_logits, "grad", None)
    )
    gradient = run()
    torch.cuda.synchronize()
    kl_value = float(
        _ChunkedForwardKL.apply(
            base.clone().detach().requires_grad_(True), teacher, weight,
            args.temperature, args.row_chunk, active, retain, fused,
        ).sum().item()
    )
    return {
        "cell": cell,
        "timing": timing,
        "peak_extra_bytes": peak,
        "fingerprint": {
            "loss": kl_value,
            "grad_norm": float(gradient.detach().float().pow(2).sum().item() ** 0.5),
            "grad_numel": gradient.numel(),
        },
    }


def _kl_epilogue_cell(inputs, args):
    weight = inputs["lm_head"]
    teacher = inputs["teacher_hidden"]
    base = inputs["draft_logits"]
    with torch.no_grad():
        target_logits = F.linear(teacher, weight)
    draft_logits = base.detach().clone().requires_grad_(True)

    def run():
        draft_logits.grad = None
        kl = _ElementwiseKL.apply(draft_logits, target_logits, args.temperature,
                                  args.row_chunk)
        kl.sum().backward()
        return draft_logits.grad

    timing, peak = _measure(
        run, args, clear=lambda: setattr(draft_logits, "grad", None)
    )
    gradient = run()
    torch.cuda.synchronize()
    with torch.no_grad():
        kl_value = float(
            _ElementwiseKL.apply(
                base.clone().detach().requires_grad_(True), target_logits,
                args.temperature, args.row_chunk,
            ).sum().item()
        )
    return {
        "cell": "kl_epilogue",
        "timing": timing,
        "peak_extra_bytes": peak,
        "fingerprint": {
            "loss": kl_value,
            "grad_norm": float(gradient.detach().float().pow(2).sum().item() ** 0.5),
            "grad_numel": gradient.numel(),
        },
    }


def main():
    args = _arguments()
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required")
    torch.cuda.set_device(0)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    # The measured cells use the shipped eager flex_attention kernel; compiling
    # it is not part of this attribution and is unavailable on some torch/triton
    # pairings. Disabling dynamo keeps torch.compile a no-op here.
    if hasattr(torch, "_dynamo"):
        torch._dynamo.config.disable = True

    inputs = _build_inputs(args)
    fused_supported = use_fused_jetspec_kl(
        inputs["draft_logits"], inputs["lm_head"], torch.bfloat16, args.temperature
    )
    if not fused_supported:
        args.cells = [cell for cell in args.cells
                      if cell not in {"kl_fused", "kl_fused_retained"}]
        if not args.cells:
            raise SystemExit(
                "requested cells are unavailable: fused JetSpec KL is not supported "
                "on this device/runtime"
            )
    model = None
    if "draft" in args.cells:
        model = _build_model(args)

    results = []
    for cell in args.cells:
        torch.cuda.empty_cache()
        if cell == "draft":
            results.append(_draft_cell(model, inputs, args))
        elif cell == "draft_logits":
            results.append(_draft_logits_cell(inputs, args))
        elif cell == "teacher_gemm":
            results.append(_teacher_gemm_cell(inputs, args))
        elif cell == "kl":
            results.append(_kl_cell(inputs, args, False, False, cell))
        elif cell == "kl_retained":
            results.append(_kl_cell(inputs, args, True, False, cell))
        elif cell == "kl_fused":
            results.append(_kl_cell(inputs, args, False, True, cell))
        elif cell == "kl_fused_retained":
            results.append(_kl_cell(inputs, args, True, True, cell))
        else:
            results.append(_kl_epilogue_cell(inputs, args))
        torch.cuda.synchronize()

    by_cell = {result["cell"]: result for result in results}
    derived = {}
    reference = by_cell.get("kl")
    for name in ("kl_retained", "kl_fused", "kl_fused_retained"):
        result = by_cell.get(name)
        if reference is None or result is None:
            continue
        derived[f"{name}_saving_ms"] = (
            reference["timing"]["median_ms"] - result["timing"]["median_ms"]
        )
        derived[f"{name}_loss_abs_delta"] = abs(
            reference["fingerprint"]["loss"] - result["fingerprint"]["loss"]
        )
        derived[f"{name}_loss_rel_delta"] = derived[f"{name}_loss_abs_delta"] / max(
            abs(reference["fingerprint"]["loss"]), 1e-12
        )
        reference_grad = reference["fingerprint"]["grad_norm"]
        derived[f"{name}_grad_norm_rel_delta"] = abs(
            reference_grad - result["fingerprint"]["grad_norm"]
        ) / max(reference_grad, 1e-12)
    if "kl" in by_cell and "kl_epilogue" in by_cell:
        derived["kl_teacher_overhead_ms"] = (
            by_cell["kl"]["timing"]["median_ms"]
            - by_cell["kl_epilogue"]["timing"]["median_ms"]
        )
        kl_loss = by_cell["kl"]["fingerprint"]["loss"]
        epilogue_loss = by_cell["kl_epilogue"]["fingerprint"]["loss"]
        derived["kl_loss_abs_delta"] = abs(kl_loss - epilogue_loss)
        kl_grad = by_cell["kl"]["fingerprint"]["grad_norm"]
        epilogue_grad = by_cell["kl_epilogue"]["fingerprint"]["grad_norm"]
        derived["kl_grad_norm_rel_delta"] = abs(kl_grad - epilogue_grad) / max(kl_grad, 1e-12)
    if "teacher_gemm" in by_cell:
        derived["teacher_gemm_two_passes_ms"] = by_cell["teacher_gemm"]["timing"]["median_ms"]

    capability = torch.cuda.get_device_capability(0)
    report = {
        "script": "tools/performance/bench_jetspec_loss.py",
        "scope": "loss-side forward+backward attribution on synthetic inputs; "
                 "no Target inference, transport, optimizer, convergence or acceptance claims",
        "config": {
            "cells": args.cells,
            "hidden": args.hidden,
            "intermediate": args.intermediate,
            "vocab": args.vocab,
            "layers": args.layers,
            "q_heads": args.q_heads,
            "kv_heads": args.kv_heads,
            "head_dim": args.head_dim,
            "target_layers": args.target_layers,
            "block": args.block,
            "anchors": args.anchors,
            "ctx_len": args.ctx_len,
            "batch": args.batch,
            "rows": inputs["rows"],
            "active_rows": inputs["active_rows"],
            "temperature": args.temperature,
            "row_chunk": args.row_chunk,
            "warmup": args.warmup,
            "iters": args.iters,
            "seed": args.seed,
        },
        "hardware": {
            "device": torch.cuda.get_device_name(0),
            "capability": list(capability),
            "total_memory_bytes": torch.cuda.get_device_properties(0).total_memory,
        },
        "software": {
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "triton": getattr(sys.modules.get("triton"), "__version__", None),
            "python": sys.version.split()[0],
        },
        "results": results,
        "derived": derived,
        "fused_supported": fused_supported,
        "parity_tolerance": _PARITY_TOL,
    }
    text = json.dumps(report, indent=2, sort_keys=True)
    print(text)
    with open(args.out, "w", encoding="utf-8") as handle:
        handle.write(text + "\n")
    diverged = [
        name for name in ("kl_retained", "kl_fused", "kl_fused_retained")
        if name in by_cell and not (
            derived.get(f"{name}_loss_rel_delta", math.inf) <= _PARITY_TOL
            and derived.get(f"{name}_grad_norm_rel_delta", math.inf) <= _PARITY_TOL
        )
    ]
    if diverged:
        raise SystemExit(
            f"loss/gradient fingerprints diverged from the reference cell for "
            f"{diverged} beyond {_PARITY_TOL:g}, or the reference cell was not "
            f"measured; the timings in {args.out} do not describe the same objective"
        )


if __name__ == "__main__":
    main()
