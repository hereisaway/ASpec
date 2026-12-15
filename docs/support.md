# Supported paths and limitations

ASpec is a source release for trusted Linux GPU training environments. The primary performance
path is SGLang + DSpark/DFlash + Qwen3 on multi-GPU systems. The
[installation guide](user-guide/installation.md) defines the tested dependency lane. CPU planning
and tests do not imply CPU training support.

## Algorithms and structures

| Path | Implemented behavior | Boundary |
| --- | --- | --- |
| DSpark / DFlash | Training, exact recovery, evaluation and export; Dense and selected MoE/attention structures | Objectives, feature bindings and assets remain algorithm-specific |
| GLM-5.3-Flash / DSpark | Official FP8 TP4 Target, five-layer BF16 Draft, DeepSpec and Red Hat loss recipes, checkpoint recovery and native export | Text-only, CP1, one Draft GPU. [Training workflow and scope](user-guide/recipes.md#glm-53-flash-dspark) |
| EAGLE3 | Recurrent TTT, full/pruned vocabulary, GQA/MHA or materialized MLA; FA4 packing/CP | No EAGLE3 MoE, anchored mode or whole-model compile |
| P-EAGLE core | Qwen3 full-vocabulary parallel model/loss, deterministic dense slots, eager/SDPA | Model/loss prerequisite only; no public trainer, COD sampler, resume, export or consumer validation; see [scope](user-guide/peagle.md) |
| Domino | DFlash block backbone plus GRU causal correction head, mixed backbone/corrected CE, both documented label layouts; training, `lambda_base` curriculum, held-out corrected/backbone observations and exact recovery with FlexAttention, CP1, padded/non-packing | No packed/CP>1, MoE, sparse attention or MTP conditioning; SGLang/native export, strict reload, proposal consumer, a bounded SpecForge comparison and bounded SGLang decode acceptance are validated; harder data, longer convergence and a formal anchor-replay training mode remain pending; see [scope](user-guide/domino.md) |
| DSpine | DFlash block backbone plus adjacent-token injection, persistent transfer codes, last-write refinement and alignment/refinement objectives; training, Plan, accumulation-window replay, exact recovery, a catalog recipe and held-out backbone/refinement/alignment observations with FlexAttention, CP1, padded/non-packing; native export/strict reload, official `dflash_config` mapping, `DSpineConsumer`, native HF-Target decode acceptance and canonical anchor protocol | No SGLang serving export or bounded SpecForge comparison yet; the one-step fixed-anchor parity tool is a validation scaffold, not a training mode; see [scope](user-guide/dspine.md) |
| Medusa heads-only | Parallel full-vocabulary future-token heads on the frozen Target post-norm state; training, exact recovery and native export; greedy and typical/nucleus sampling candidate-tree acceptance via a standalone Hugging Face evaluator; SDPA CP1, MBS1, non-packing, REPLICATE, one node | No packing/CP or warmstart; no SGLang Medusa integration or production-serving claim; see [scope](user-guide/medusa.md) |
| EAGLE4 | Dense and selected upstream MoE; Draft/candidate stages; packing/CP and native assets | Candidate Top-K forward-KL is explicitly implemented from public semantics, not an unpublished official recipe; no serving integration |
| DFlash2 | Experimental full/causal/SWA training with Flex, cuDNN THD or FA4 packing/CP | Experimental objective; no claim to reproduce an official training recipe |
| JetSpec | Qwen3-style causal parallel Draft head and temperature-scaled forward-KL objective, reused DFlash block machinery; chunked full-vocabulary KL, explicit causal visibility, exact recovery with FlexAttention, CP1, padded/non-packing, SGLang/native export, strict reload and a proposal consumer | No tree builder or long-run convergence claim; CPU causal packing and direct unmasked Draft calls fail closed; see [scope](user-guide/jetspec.md) |
| MTP-conditioned DSpark / DFlash | Target-side frozen native Qwen3.5 features, token/hidden dual-anchor training, exact recovery and strict native assets; legacy Draft-side assets retained | Dense full GQA, CP1, MBS1, REPLICATE, one node, non-packing, decay objective; Target capture PP1/unquantized; no generic serving consumer |
| Native MTP | Qwen3.5-9B Dense recurrent or [independent predictors](user-guide/algorithms.md#independent-prediction-layers), Qwen3.6-35B-A3B MoE single predictor, frozen Target embedding/head, multi-step training and recovery | The recurrent Dense predictor supports SDPA CP1 and FA4 packing with CP. Independent Dense predictors are validated with SDPA CP1 and single-GPU FA4 packing. CP > 1 remains unvalidated for independent predictors. MoE supports SDPA CP1, one node, non-packing (FA4 backward with head_dim=256 fails on SM100). Single predictors support export/stitch. Independent predictors use ASpec native export and have no validated serving consumer. Ling-3.1-flash is outside this scope |
| Dense / Qwen MoE / Ling MoE | Structure-specific FFNs, routing state, checkpointing and strict assets | No promise of every algorithm × structure combination |
| MHA/GQA / materialized MLA | Explicit head geometry and tensor bindings | MLA materializes K/V; no absorbed-MLA claim |
| SWA / CSA / QSA / DSA | Explicit window or staged compressed/indexed structures; native assets where required | DSA uses per-query raw-token selection on DSpark/DFlash GQA/MHA; no CSA2 or arbitrary structure combinations; short contexts may be slower |

Use [recipes](user-guide/recipes.md), [algorithm details](user-guide/algorithms.md) and
[structure details](user-guide/structures.md) to choose a concrete configuration. A configuration
passing Plan validation establishes legality, not performance, convergence or downstream quality.

## Execution and assets

- Experimental upstream Megatron Core Target/Draft adapters cover Qwen3-8B dense DSpark,
  single-node PP1 and independent Target and Draft TP1/TP2 at CP1 for unpacked training.
  Packed Drafts use TP1. Fixed-feature and online SGLang training are validated at CP1 and
  CP2 with cuDNN, including rank-local feature transfer over NVLink. The roles select backends
  independently and use separate environments. See [scope and validation](user-guide/megatron.md)
  for current evidence and numerical/replay boundaries; no Core fork is required.
- Single-node online training supports required NVLink and explicitly selected Store/transport paths.
  With packing enabled, DSpark/DFlash full and sliding attention preserve document semantics with
  FA4 or native cuDNN flattened-token execution at CP1 and above. Selected-entry CSA/QSA/DSA
  packing/CP remains FA4-only.
- Shared Target capture supports independent single-node Drafts, progress, packing/CP views,
  evaluation, recovery and tracking. Shared multi-node execution and online weight synchronization
  are outside scope.
- Static homogeneous multi-node single-Draft training supports node-local model parallelism,
  explicit transports and required node-local feature affinity. Elastic membership and cross-node
  Target TP are outside scope. Preflight and throughput checks do not certify all failure modes.
- Offline feature replay is single-node, single-Draft, CP1 with CPU Store/TCP transport.
- SGLang export is accepted only when the actual structure can be faithfully represented. CSA/QSA/DSA,
  materialized MLA and EAGLE4 use native assets where required; strict loading/proposal components
  do not provide a serving scheduler or arbitrary Target-cache compatibility.

## Known limitations

Measured training-loss and verifier-acceptance results are available in the
[Qwen3-8B DSpark comparison](benchmarks/dspark-alignment.md) and
[CP comparison](benchmarks/dspark-cp-alignment.md). Their configurations and
validation scope are recorded in those reports.

- Short functional training and exact-recovery tests do not certify long-run model quality, every
  hardware/backend combination, or CUDA driver/DMA/RDMA hardware-hang recovery.
- Static node-local multi-node acceptance covers whole worker Ray/GPU process loss, fencing and
  exact restart with a new node/attempt identity. Host power loss, arbitrary partitions and
  unreturning native/driver operations remain unverified; see [fault validation](contributing/validation.md#whole-worker-node-loss-and-recovery).
- Some short runs do not observe a requested pipeline event and correctly report
  `incomplete_evidence`; absence must not be relabeled successful activation.
- Repeated SGLang engine startup/shutdown has produced upstream `resource_tracker` warnings.
  No GPU-process residue in a bounded check does not certify every OS shared-memory resource.
- Original benchmark environments remain attached to their results. They do not automatically
  certify the current dependency lane. [Benchmark guidance](user-guide/benchmarks.md) distinguishes
  input capacity, sampled supervision and quality.

### Decode reproducibility

Repeated greedy evaluation of the Qwen3-8B DSpark recipe has produced different output token IDs
under default SGLang inference settings with radix cache enabled. Default-inference repeatability
is therefore not established.

For controlled comparisons, use `--deterministic-inference` on the evaluator. The
[framework comparison](benchmarks/dspark-alignment.md) and separate
[CP quality comparison](benchmarks/dspark-cp-alignment.md) use this option and normal
radix cache: output token IDs match across Target-only decoding, the reported Drafts
and all repeats. That result applies to its stated
configuration, not to the default inference mode. See [evaluation](user-guide/evaluation.md) for
the command and failure reporting.
