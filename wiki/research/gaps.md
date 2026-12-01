---
title: "Unknowns contradictions and next literature searches"
type: research-ledger
status: active
updated: 2026-12-01
sources: ["S02", "S03", "S06", "S07", "S08", "S09", "S10", "S12", "S25", "S27", "S28", "S29", "S30", "S31", "S33", "S36"]
---

# Unknowns contradictions and next literature searches

**Research update 2026-11-25:** the three reported Macs completed a GPU Flower/Tailscale pilot ([report](../experiments/2026-11-24-three-mac-gpu-federation.md)). Open measurements remain M1 energy/thermals on the GPU three-epoch curve (peak 2.26 GB copied; sampler now runs without MLflow), sustained thermal speed, Tailscale direct-vs-relay goodput, Three-Mac `gpu_ane` is measured (test 28.17 vs GPU FedAvg 25.10; [report](../experiments/2026-11-30-three-mac-gpu-ane-4096.md)); `split` is not. Packed local ANE 800 steps on the Air, scored on GPU, is measured (test 26.89 vs GPU packed 24.37; [report](../experiments/2026-11-30-packed-local-ane-4096.md)). Independent concurrent GPU workers now exist for the six-step pilot; recipe calibration and a shared-state gradient control do not.

**Research update 2026-11-27:** the [training optimization strategy](training-optimization-strategy.md) adds open measurements: the per-client split of the 55–87 s round barrier, Pro and M1 step rates and memory without checkpointing, codec error on longer-interval deltas, and the perplexity effect of packing, larger K, compressed transport, outer momentum, and FFA-LoRA. Only offline Air step costs and codec errors on the 2026-11-24 deltas are measured.

This ledger distinguishes missing implementation, missing evidence, and incomplete literature coverage. It is not a backlog of already solved research problems. Entries are reprioritized for [decision 0003](../decisions/0003-build-target.md).

| Priority | Gap or contradiction | Why it matters | Resolution |
|---|---|---|---|
| P0 | **Explicit ANE training is unpinned.** ANEForge, Orion, and maderix are named in `macreduce train-plan`. Orion and maderix have no import to probe. None has been executed | The course comparison is explicit call versus GPU | Pin one commit in a separate environment, run one step, and require a compute plan or power trace before keeping a perplexity |
| P0 | **No second Mac** | Multi-Mac FedAvg exists ([2026-11-29](../experiments/2026-11-29-three-mac-4096-federation.md), test 25.10). Packed union 800 (24.37), union 2,400 (25.80), and Air shard 800 (27.55) exist ([token controls](../experiments/2026-11-30-packed-local-token-controls.md)). All-reduce and `12288` do not | Do not treat +0.73 ppl as a missing-token effect; extra union tokens overfit. Federation helps vs one shard |
| P0 | **Overlap of Neural Engine inference and GPU training is unmeasured** | Future scope, not the course rubric | Leave it out of the scored table |
| P0 | **Scheduler code exists; the course question moved.** Placement for serving is implemented. The 10-805 proposal is federated QLoRA, not the serving sweep | The old "nothing is built" line was stale | [federated](../../src/macreduce/federation/federated.py), [proposal](../../docs/proposal.md) |
| P0 | **Does the serving drafter execute on the ANE of this M4?** A decoder block's linear and matmul ops are planned on the Neural Engine. The saved run had two bandwidth samples at 14 GB/s, and the three-sample gate left that 0.000170 s time out of the ranking ([decoder](../../evidence/ane-decoder/README.md)). A 28-layer Qwen3-0.6B-shaped forward compiled once at 0.0207 s with 1,213 Neural Engine ops; the package was not saved because the disk is full ([infer](../../evidence/infer-qwen3/README.md)) | The pinned Qwen3 weights are still not the Core ML weights. mactop remains system-wide | Free enough disk to save the 28-layer package, then compare a converted draft's tokens with MLX |
| P0 | **Stock speculative decoding** matches greedy tokens for Qwen2.5 at the depths in the old sweep, and for Qwen3 at depths 1, 2, and 4. Qwen3 depth 8 mismatches the short prompt at token 26 ([Qwen3 check](../../evidence/serve-equivalence-qwen3/README.md)). [S33](../sources/S33.md) lists other divergences | A speed number at a diverging depth is invalid | Keep the token diff on every depth. Do not score Qwen3 depth 8 until the short-prompt mismatch is gone |
| P0 | **Literature on adaptive speculation depth and KV reuse policies not searched** | The primary candidate could duplicate a published rule | Searches listed in [related work](related-work.md); read nearest two papers in full; log results |
| P1 | **Second Mac, RAM, and link are unknown** | D3's remote arm still needs a measured link. Training peers now exist. Direct Tailscale path on the 2026-11-28 test and the 2026-11-29 ~49-minute run; not a DERP/relay study. M1 peak on the long run is **2.26 GB** from that worker (checkpointing off; same as M4 graph peak). M1 energy/thermals still missing | Copy M1 `system.jsonl` on a later run with mactop; record `tailscale ping` / `netcheck`; do not assume Thunderbolt 5 RDMA ([S28](../sources/S28.md) lists JACCL provider bugs) |
| P1 | **Disaggregation crossovers disagree:** [S30](../sources/S30.md) favors the split up to 8K ctx; [S31](../sources/S31.md) favors it only from about 32K on code | A single crossover number is workload- and hardware-specific | Treat crossover as the output of the D3 rule, parameterized by prefix length, bytes, link rate, local prefill rate |
| P1 | **Hidden runtime state changes costs:** KV dtype mismatch slow path ([S30](../sources/S30.md)); rotating-cache path divergence ([S33](../sources/S33.md)); Core ML compile cache 0.7–1.4 GB per bucket and minutes of cold compile ([S29](../sources/S29.md)) | A cost model that ignores state will be wrong | Log dtype, cache type, compile state, and warm or cold in every run manifest |
| P1 | **Energy telemetry:** `powermetrics` is package-level and needs privileges; no per-process attribution | Joules can only be a labeled estimate | Report as estimate with method, or omit; never zero |
| P2 | **Trainer gaps retained:** token weighting changes source influence; MLX gradient audit and 100-step check unrun; model is the 29,888-parameter toy | Only matters if training work resumes | [Heterogeneity](../guides/heterogeneity.md), [MLX validation](../guides/mlx-validation.md) stay as guides |
| P2 | AirTrain README bandwidth figures inconsistent in one example ([S03](../sources/S03.md)) | Unchanged | Not on the critical path |
| P2 | ANE/mactop counters unavailable in sandbox | Cannot infer zero use | Normal terminal plus isolated workloads when the gate runs |
| P2 | M5 unavailable; not planned | None for decision 0003 | Drop unless hardware appears |

## Research search coverage: 2026-10-25 local date

Fetched and read in full, as primary README or doc text: maderix/ANE top README, t8/hypura, AtomGradient/hybrid-ane-mlx-bench, eejd/rs-ane-infer, zw5/ane-fieldfare, RavenXAILabs/mlx-distributed-lora, tc3oliver/laya-apple, BTankut P/D DGX Spark plus Mac Studio, Aileuxe/mac-spark-playbook, MLX data- and tensor-parallel example pages, coremltools compute-units section; read in part: `mlx_lm/generate.py` speculative path and four mlx-lm issue bodies with 28 titles. The EXO README fetched on 2026-10-25 was byte-identical to [S18](../sources/S18.md) (SHA-256 match); API metadata shows the repository is not archived and names no successor. GitHub repository search was used only to resolve URLs the user described; search results were not treated as evidence.

Not covered: the AtomGradient paper PDF and its "hybird-batch-prefill-on-ane" successor; ANE-LM; Turbo Fieldfare; `PERFORMANCE.md` and `SpeculationPolicy` source in ANE Fieldfare; laya-apple's support-matrix and benchmark files; the DGX-Mac benchmark reports under `docs/`; any academic literature on adaptive speculation or KV reuse. These are leads, not read sources.

## Retrieval issues and provenance

2026-10-25: the uploaded `distributed-0.html` is a text rendering of the same MLX 0.32.4 "Distributed Communication" page as [S02](../sources/S02.md) (identical headings and sentences, different serialization and byte length); it was not intaken and S02 bytes were untouched. `https://ml-explore.github.io/mlx/build/html/examples/distributed_data_parallel.html` and `.../distributed_tensor_parallel.html` returned 404; the correct paths `examples/data_parallelism.html` and `examples/tensor_parallelism.html` were found from S02's link targets and saved as [S35](../sources/S35.md) and [S34](../sources/S34.md). `mlx_lm/examples/pipeline_generate.py` returned 404 on `main`; pipeline parallelism is therefore cited only from the EXO README. Apple Developer pages for `MLComputeUnits` and `MLComputePlan` returned a JavaScript-required shell with no content and were not saved; the coremltools guide was used instead ([S36](../sources/S36.md)). Earlier issues from 2026-10-22 remain as recorded in the log.

## Claim-resolution rules

When sources disagree, retain both claims with scopes and versions; inspect primary implementation or run an experiment. Never resolve a conflict by silently choosing the more exciting number. Distinguish public supported APIs, private experimental interfaces, inferred hardware presence, and measured execution. Report "not inspected" where appropriate. A green wiki lint result checks structure, not the truth of this ledger.
