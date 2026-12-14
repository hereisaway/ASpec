# DSpine Draft training

DSpine adds adjacent-token injection, persistent transfer codes and candidate
refinement on the retained DFlash block backbone. ASpec supports the
model/objective, Plan compilation, the trainer, exact resume, a catalog recipe,
held-out observations, native export/strict reload and a proposal consumer.
SGLang serving acceptance remains a follow-up.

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

## Recipe and held-out observations

The catalog recipe is `configs/recipes/dspine_qwen3_8b.yaml` (Qwen3-8B Target,
one Target GPU plus two Draft GPUs, 4K, FlexAttention, CP1, no packing,
`inference.store_last_hidden_states=true`). `aspec recipes plan dspine` compiles
it before backend startup. The smaller
`configs/examples/dspine_qwen3_8b_4k_tcp.yaml` remains a supplementary smoke
example.

Held-out evaluation reuses the same forward and sampled anchors and reports:

- `eval/dspine/backbone_ce`, `eval/dspine/backbone_l1`,
  `eval/dspine/refinement_ce`, `eval/dspine/refinement_l1`,
  `eval/dspine/refinement_loss`, `eval/dspine/alignment_loss` and
  `eval/dspine/alignment_ce`;
- `eval/dspine/backbone_acc` and `eval/dspine/refinement_acc`, so the backbone
  argmax and the refined shortlist argmax can be compared on the same rows.
  Refinement scores the draft's own top-k shortlist using the ground-truth
  predecessor token, so refinement accuracy measures the corrected ranking of
  proposals the draft already generated;
- the usual per-position backbone `eval/ploss_i` / `eval/acc_i` and
  `eval/simulated_acc_len`;
- `eval/dspine/replacement_probability`, which records the scheduled training
  probability for the current step; evaluation runs in `model.eval()` and does
  not apply predecessor replacement.

Component pairs are pooled by numerator and eligible denominator across the
evaluation set and the data-parallel group before one division. This keeps a
sparsely supervised microbatch from counting as much as a dense one.

## One-step parity and short loss curves

`tools/validation/dspine_one_step_parity.py` is an opt-in validation scaffold.
`prepare` writes a deterministic tiny fixture; `run` executes one fixed-anchor
forward/backward pass and records the loss, component values, per-position
observations, logits statistics and gradient norms. `compare` checks a second
report against a reference (for example from SpecForge) with explicit
tolerances and fails closed on a different fixture digest.

For a bounded comparison, use the same starting weights, tokenized samples,
Target features, explicit anchors, `block_size`, decay weighting, attention
backend and `accumulation=1`. Turn shuffle off and set
`dataset.length_group_size=1` so both sides consume rows in the same order. Then
compare the one-step components and logits before running a short loss curve with
the same `total_steps`, warmup and replacement schedule. Repeat the protocol with
`accumulation>1` to check the window replay separately.

## Training and exact resume

The recipe above uses `aspec/config/dspine_qwen3_8b_draft_config.json`. Plan
records the DSpine objective, the full `dspine_config` block and the Target
feature contract before backend startup.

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

`tests/cpu/test_dspine.py` covers the model/loss contracts and the held-out
accuracy components; `tests/cpu/test_dspine_integration.py` covers registration,
Plan fail-closed, trainer dispatch, the window replay (shared coefficient and RNG
restoration), held-out component reduction and exact-resume topology;
`tests/cpu/test_dspine_validation.py` covers the fixed-anchor one-step report and
comparison helpers.

A tiny two-layer CUDA bf16 FlexAttention smoke exercises the trainer replay path:
the prepass pools a finite alignment coefficient, the replay produces finite
gradients on all trainable parameters, and the RNG state is unchanged across the
prepass/replay boundary. A fixed-anchor one-step report on the same backend is
deterministic across repeated runs (`loss=81.4259`, 33 finite gradient norms).

A bounded 8-step Qwen3-8B recipe run (one Target and one Draft GPU, 900 train /
100 held-out conversation samples, accumulation 2, `max_seq_length=1024`,
shuffle and length grouping disabled, `num_proc=1`) recorded backbone,
refinement and alignment observations at steps 4 and 8. A separate 4-step
segment followed by an exact resume to step 8 reproduced the uninterrupted
steps 5–8 losses bit-for-bit (`3934.951172`, `4017.343262`, `2830.446533`,
`2317.530273`) and the step-8 held-out summary (`loss=2164.8999`,
`backbone_ce=12.1870`, `refinement_ce=3.0317`, `alignment=0.9027`,
`backbone_acc=refinement_acc=0.0346`, `sim_acc_len=0.06`). This is
integration/recovery evidence on synthetic data, not convergence, throughput or
acceptance.

## Native export and proposal consumer

`aspec recipes export --checkpoint <checkpoint_dir> --output <asset_dir>` (or
`convert_to_hf --format aspec`) writes a native asset that strictly reloads every
tensor, including the persistent
`transfer_codes`, `transfer_ready` flag and the adjacent-injection readouts,
writes and gates. The frozen Target output head is borrowed, not stored, so the
native manifest lists it under `borrowed_tensors`. The published checkpoint's
`dflash_config.selected_prefix_code_bridge` layout is normalized into ASpec's
flat `dspine_config` on load, and `official_dspine_config` maps it back on request.
The bridge keeps the token-code width (`code_size`, ASpec `transfer_rank`)
separate from the projected message width (`rank`, ASpec `message_size`); the
`exact_sender` last-write refinement object supplies the shortlist width
(`head_topk`, ASpec `top_k`), and the bridge write covers every one-based draft
layer. A pinned Tencent `config.json` round-trips in both directions, and the
decoder-depth/`target_layer_ids` swap follows the Domino export contract.
SGLang serving export fails closed because the published layout uses a
serving-specific candidate sampler that ASpec does not represent; use
`--format aspec`.

`aspec.draft_artifact.DSpineConsumer` builds one block proposal from a known
prefix, ordered Target layer features and the borrowed Target output head. It
runs the block-parallel DFlash backbone with the same causal block mask as
training, takes the draft's own top-k shortlist and rescores each position
sequentially with the exact last-write refinement. Each position uses the token
selected at the previous position as its predecessor (the anchor for the first
proposal), matching the training refinement contract. It fails closed on a
wrong algorithm, block size, uninitialized transfer space, missing head shape or
a proposal beyond `max_position_embeddings`. The caller still owns the verifier,
KV cache and acceptance.

The published DSpine checkpoint layout also carries a serving-specific candidate
sampler; SGLang decode acceptance and a bounded SpecForge comparison remain
follow-up work.
