# Copyright 2026 Ant Group Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Measure DSpine greedy acceptance and decode equality with a HF Target."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import torch


def _parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--draft", type=Path, required=True,
                        help="Native --format aspec DSpine asset directory")
    parser.add_argument("--target", required=True)
    parser.add_argument("--prompts", "--data", dest="prompts", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--samples", "--limit", dest="samples", type=int, default=8)
    parser.add_argument("--max-new-tokens", type=int, default=32)
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--candidate-pool-size", type=int, default=None,
                        help="override the asset's configured top-k shortlist width")
    parser.add_argument("--device", default=None)
    parser.add_argument("--dtype", choices=("bfloat16", "float16", "float32"),
                        default="bfloat16")
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument("--disable-thinking", action="store_true",
                        help="match a non-thinking training corpus")
    return parser.parse_args()


def _load_draft_manifest(draft: Path) -> dict:
    path = draft / "export_manifest.json"
    if not path.is_file():
        raise FileNotFoundError(f"missing native export manifest: {path}")
    manifest = json.loads(path.read_text())
    if manifest.get("algorithm") != "dspine":
        raise ValueError("requires a DSpine native asset")
    if manifest.get("storage_format") != "aspec_native":
        raise ValueError("requires an --format aspec native DSpine asset")
    return manifest


def run(args) -> dict:
    if min(args.samples, args.max_new_tokens, args.repeats) < 1:
        raise ValueError("use positive sample, token and repeat budgets")
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from aspec.commands.evaluate_draft import load_prompts
    from aspec.draft_artifact import load_native_draft
    from aspec.inference.dspine_consumer import DSpineDecoder, HFDSpineVerifier
    from aspec.inference.medusa_consumer import HFCausalVerifier

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    dtype = getattr(torch, args.dtype)
    manifest = _load_draft_manifest(args.draft)
    tokenizer = AutoTokenizer.from_pretrained(
        args.target, trust_remote_code=args.trust_remote_code
    )
    prompts = load_prompts(
        args.prompts, tokenizer, args.samples,
        enable_thinking=False if args.disable_thinking else None,
    )
    target = AutoModelForCausalLM.from_pretrained(
        args.target, torch_dtype=dtype, trust_remote_code=args.trust_remote_code
    )
    target.to(device).eval()
    draft = load_native_draft(args.draft, device=device, dtype=dtype)
    target_layer_ids = getattr(draft.config, "target_layer_ids", None)
    if not isinstance(target_layer_ids, list) or not target_layer_ids:
        raise ValueError("DSpine asset requires target_layer_ids")
    target_hidden = getattr(target.config, "hidden_size", None)
    if target_hidden is not None and int(target_hidden) != int(draft.config.target_hidden_size):
        raise ValueError("Target hidden size disagrees with the DSpine target_hidden_size")
    verifier = HFDSpineVerifier(target, target_layer_ids, device=device)
    decoder = DSpineDecoder(
        draft, verifier, candidate_pool_size=args.candidate_pool_size
    )
    baseline_verifier = HFCausalVerifier(target, device=device)
    generation_config = getattr(target, "generation_config", None)
    eos = getattr(generation_config, "eos_token_id", None)
    if eos is None:
        eos = tokenizer.eos_token_id
    results = []
    for ids in prompts:
        prefix = torch.tensor(ids, dtype=torch.long)
        baseline = baseline_verifier.greedy_generate(
            prefix, max_new_tokens=args.max_new_tokens, eos_token_id=eos
        )
        runs = [
            decoder.generate(prefix, max_new_tokens=args.max_new_tokens,
                             eos_token_id=eos)
            for _ in range(args.repeats)
        ]
        first = runs[0]
        equal = (
            first["token_ids"][len(ids):].tolist()
            == baseline["token_ids"][len(ids):].tolist()
        )
        results.append({
            "prompt_sha256": hashlib.sha256(
                json.dumps(ids).encode("utf-8")
            ).hexdigest(),
            "prompt_tokens": len(ids),
            "generated_tokens": first["generated_tokens"],
            "verifier_calls": first["verifier_calls"],
            "acceptance_length": first["acceptance_length"],
            "proposed_draft_tokens": first["proposed_draft_tokens"],
            "accepted_draft_tokens": first["accepted_draft_tokens"],
            "decode_equal": equal,
            "repeat_stable": all(
                run["token_ids"].tolist() == first["token_ids"].tolist()
                for run in runs[1:]
            ),
        })
    total_tokens = sum(item["generated_tokens"] for item in results)
    total_calls = sum(item["verifier_calls"] for item in results)
    if total_calls < 1:
        raise ValueError("Acceptance measurement produced no verifier calls")
    total_proposed = sum(item["proposed_draft_tokens"] for item in results)
    total_accepted = sum(item["accepted_draft_tokens"] for item in results)
    report = {
        "schema_version": "aspec.dspine-acceptance/v1",
        "draft_manifest_sha256": hashlib.sha256(
            (args.draft / "export_manifest.json").read_bytes()
        ).hexdigest(),
        "target": args.target,
        "prompts": str(args.prompts),
        "prompt_count": len(results),
        "max_new_tokens": args.max_new_tokens,
        "candidate_pool_size": decoder.consumer.top_k,
        "repeat_count": args.repeats,
        "block_size": decoder.block_size,
        "target_layer_ids": list(verifier.target_layer_ids),
        "device": device,
        "device_name": (
            torch.cuda.get_device_name(torch.device(device))
            if device.startswith("cuda") else None
        ),
        "dtype": args.dtype,
        "draft_algorithm": manifest.get("algorithm"),
        "asset_storage_format": manifest.get("storage_format"),
        "acceptance_length": total_tokens / total_calls,
        "acceptance_convention": (
            "generated_tokens / verifier_calls; includes the bonus token"
        ),
        "draft_token_acceptance_rate": (
            total_accepted / total_proposed if total_proposed else None
        ),
        "decode_equal": all(item["decode_equal"] for item in results),
        "decode_equal_applicable": True,
        "repeat_stable": all(item["repeat_stable"] for item in results),
        "results": results,
    }
    try:
        serialized = json.dumps(report, indent=2, sort_keys=True, allow_nan=False)
    except ValueError as exc:
        raise ValueError("Acceptance report contains non-finite metrics") from exc
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(serialized + "\n")
    print(serialized)
    return report


def main():
    run(_parse_args())


if __name__ == "__main__":
    main()
