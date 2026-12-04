# DSpine Draft training

DSpine adds adjacent-token injection, persistent transfer codes and candidate
refinement on the retained DFlash block backbone. ASpec now supports the
model/objective, Plan compilation, the trainer and exact resume. Recipes,
native export, proposal consumers and serving acceptance remain follow-ups.

## References

- [Tencent/DSpine](https://github.com/Tencent/DSpine) @
  `75cade7ab0307fc2daac8eda95337705226b217e` for the architecture, inference
  implementation and published checkpoint layout.
- [SpecForge DSpine training](https://github.com/sgl-project/SpecForge/pull/965)
  merge `eaa6b03f6b4a65f38954fa0ebc13e59a8f295d02` and the objective corrections in
  [PR #1038](https://github.com/sgl-project/SpecForge/pull/1038) merge
  `1b5c0dde137a28447606ffb6078e01eddfa77980`.
- SpecForge [issue #1170](https://github.com/sgl-project/SpecForge/issues/1170)
  documents a stale-config hazard when replacing a draft config after construction.
  ASpec reads the resolved `DSpineConfig` at use time and does not need a mutable
  online-model alias.

## Selected scope

Training targets one dense full-attention DFlash backbone such as Qwen3-8B with
padded inputs, `draft_context_parallel_size=1`, FlexAttention and no packing.
Native MTP conditioning, MoE FFNs, sparse attention, packed documents, CP>1,
SDPA/FA4/cuDNN training and whole-model compile fail closed at Plan time.

## Components

- `DSpineConfig(DFlashConfig)` requires causal draft attention and validates the
  transfer rank, message size, top-k width, replacement schedule and alignment
  weights.
- `AdjacentInjection` owns the persistent `transfer_codes` table, per-layer readouts,
  gated predecessor messages and per-layer feature writes. Each block's anchor code
  and the previous position's feature condition the next position's write.
- `DSpineDraftModel.initialize_transfer_space` builds whitened token codes and
  readout directions from the frozen Target output head.
- `DSpineDraftModel.refine` applies the exact last-write refinement used for candidate
  rescoring.
- `DSpineModel` reuses ASpec anchor sampling, block masks, Target features and DFlash
  reductions. It adds backbone CE/L1, candidate refinement CE/L1, transfer-code
  alignment, the alignment warmup and the predecessor-replacement schedule. It
  always consumes the Target post-norm state for the teacher distribution.
- `DSpineTrainer` reuses the DFlash optimizer/checkpoint path and adds the
  accumulation-window replay described below.

## Training and exact resume

The example config is `configs/examples/dspine_qwen3_8b_4k_tcp.yaml` with
`aspec/config/dspine_qwen3_8b_draft_config.json`. Plan records the DSpine
objective, the full `dspine_config` block and the Target feature contract before
backend startup.

The objective follows SpecForge #1038:

- backbone and refinement terms are finalized per microbatch; refinement CE/L1
  use microbatch-wide eligible means and are not pooled across microbatches;
- one detached backbone-CE coefficient (`alignment_ce`) is shared by every
  microbatch in an optimizer window. The trainer runs a no-grad prepass over the
  window, pools `sum(backbone_ce) / sum(token_weight)`, restores the CPU/CUDA RNG
  state, then replays the same microbatches with gradients;
- the replay sums microbatch numerators and divides by the total sequence count,
  matching the DFlash accumulation contract.

Checkpoint topology pins the algorithm (`dspine`), `block_size`, loss/weighting
parameters and the whole `dspine_config` block, including the transfer rank,
top-k width, warmup and replacement schedule. Exact resume requires that complete
topology and the RNG state; changing any of those fields requires
`continual_training=true` for a weights-only new stage.

## Validation and limits

`tests/cpu/test_dspine.py` covers the model/loss contracts and
`tests/cpu/test_dspine_integration.py` covers registration, Plan fail-closed,
trainer dispatch, the window replay (shared coefficient and RNG restoration) and
exact-resume topology.

A tiny two-layer CUDA bf16 FlexAttention smoke exercises the trainer replay path:
the prepass pools a finite alignment coefficient, the replay produces finite
gradients on all trainable parameters, and the RNG state is unchanged across the
prepass/replay boundary. This is a functional smoke, not convergence, throughput,
SpecForge parity or decoding acceptance.

The published DSpine checkpoint layout uses a `dflash_config` code bridge and a
serving-specific candidate sampler. A runnable recipe, native export, proposal
consumer/acceptance and a bounded SpecForge comparison are follow-up work.
