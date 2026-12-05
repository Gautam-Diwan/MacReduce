---
title: "Five-client packed int8 split federation, 12,288 lines, 80 rounds, heterogeneous K"
type: experiment
status: measured
updated: 2026-12-05
sources: []
---

# Five-client packed int8 split federation, 12,288 lines, 80 rounds, heterogeneous K

## Question and preregistered hypothesis

Does `--mode split --data-size 12288 --heterogeneous` (FedNova, shards ∝ quiet K, extra K only on M4 GPUs) beat [five-client 4096 split](2026-12-01-five-client-split-4096.md) test **26.04** and stay competitive with [GPU FedAvg 4096](2026-11-29-three-mac-4096-federation.md) test **25.10**? Predicted ~**8.6** shard-epochs; subset curve rising after ~v10 would support overfit. Predicted wall ~**2.2 h** (M1-bound). Falsify quality if full test is worse than 26.04; falsify wall if Air GPU extra K, not M1, sets the barrier.

## Reproduction

America/New_York 2026-12-04 22:13 – 2026-12-05 01:22 (80 rounds **3:08:31**) then ~23 min GPU full val+test. Run `b8d05237-0272-42a4-80ca-9fd45ad293e5`, plan hash `9dc4e4d12a194b83…`, `data_hash` `27a801a02f80ef76…`. Commands and redacted JSONL: [evidence/federation-split-5-12288-2026-12-05](../../evidence/federation-split-5-12288-2026-12-05/README.md). Tensors: `runs/federation-split-5-12288-k-shards/`. This Air copy has **no Pro worker directories**; Pro times are coordinator `rounds.jsonl` only.

Quiet K: Pro GPU **96**, Air GPU **80**, others **32**. Air GPU **32** on rounds **1, 11, 21, 31, 41, 51, 61, 71**. pᵢ **0.353 / 0.118 / 0.294 / 0.118 / 0.118**. Wire int8 **5,827,584** B. GPU eval on the Air.

## Raw artifacts and validity checks

Coordinator `evaluations.jsonl` 11 rows (`device=gpu`); `rounds.jsonl` 80; version 80. Flower 5/0 every round. τ_eff **68.7** on 80-step Air-GPU rounds, **54.6** on overlap (pᵢ from quiet K, actual Air GPU K=32). FedNova vs FedAvg cosine median **0.97**, min **0.83**; norm ratio median **1.83**. Air ANE `worker.json`: updates **2560**, backward retries **1365**, peak **0.82 GB**. Air GPU peak **2.26 GB**, updates **6016**. M1 GPU updates **2560**, peak **1.36 GB** (checkpointing). Test lines 533/563 truncated to 512 (same warning as GPU FedAvg). Workers printed UNAVAILABLE until listen (expected). Tailscale mostly `direct`; one `derp/nyc` blip in the Air GPU log.

## Results

### Quality (measured, GPU eval)

| Version | Split | this run ppl | split-5 4096 | GPU FedAvg 4096 |
|---|---|---:|---:|---:|
| 0 | val 40 | 61.74 | 61.74 | 61.74 |
| 10 | val 40 | **23.29** | 24.74 | 24.68 |
| 20 | val 40 | 23.50 | 24.87 | 24.24 |
| 30 | val 40 | 24.60 | — | — |
| 40 | val 40 | 25.13 | — | — |
| 50 | val 40 | 25.69 | — | — |
| 60 | val 40 | 25.96 | — | — |
| 70 | val 40 | 25.96 | — | — |
| 80 | val 40 | 25.65 | — | — |
| last | **full val** | **27.20** | **26.74** (v25) | **25.83** (v25) |
| last | **full test** | **26.54** | **26.04** | **25.10** |

Packed GPU local test **24.37**; packed ANE local **26.89**; 3-Mac ane **27.40**; gpu_ane **28.17**. Do not report subset **23.29** as the arm.

### Systems (measured)

Barrier mean **140 s** (min 101, max 216). Cycle-timer sum **3.14 h**. Residual after the slowest client mean **21 s**. Pro GPU **70.6 s** mean for K=96 (69–75 s) the whole night. Pro ANE **31.9 s**. Air ANE **48.3 s**. M1 mean **103 s** (77–191). Air GPU mean **102 s** (65–158). **43/80** rounds Air GPU compute **> M1**. Straggler: v1–20 all M1; v61–80 all Air GPU.

| Client | Mean compute | s/step | Peak MLX | ANE retries |
|---|---:|---:|---:|---:|
| M4 Pro GPU (from rounds.jsonl) | 70.6 s | 0.74 | unknown here | — |
| M4 Pro ANE (from rounds.jsonl) | 31.9 s | 1.00 | unknown here | unknown here |
| M4 Air GPU | 102.3 s | 1.43 | **2.26 GB** | — |
| M4 Air ANE | 48.3 s | 1.51 | **0.82 GB** | **1365** |
| M1 GPU | 103.0 s | 3.22 | 1.36 GB | — |

Eval 40-batch times 82–**164 s** (v40). Finish eval: subset 92 s, full val **624 s**, full test **661 s**.

## Interpretation and next step

**Supported:** the K map, overlap Air K=32, FedNova, and shards ∝ K **ran**. Extra K on **Pro GPU** filled idle as designed (~70 s vs M1 ~100 s). Full test **26.54 is worse** than 4096 split-5 **26.04** and GPU FedAvg **25.10**. Subset **rose after v10** (overfit / ~8.6 epochs). Wall **3.1 h**, not 2.2 h, because **Air GPU extra K** plus eval+ANE on the same SoC made Air GPU the late-run straggler.

**Inferred:** extra unique lines did not beat smaller-prefix FedAvg. Down-weighting ANE to ~12% did not cancel ANE-quality + small-shard overfit. Idle-fill belongs on the Pro GPU only; keep Air GPU at K=32 if it hosts eval and/or ANE.

**Not supported:** 12288 split-5 as a quality upgrade; extra K on the eval-host Air GPU; ANE as the quality engine. GPU `--heterogeneous` 12288 remains **unmeasured**. Uniform-K 12288 five-client control remains **unrun**.

**ANE policy (from this run + prior):** use **M4** 28-block ANE as a **K=32, small-pᵢ** extra replica (~0.82 GB, ~32–48 s). Do not use M1 ANE. Do not extra-K ANE. Do not extra-K GPU on a Mac that also trains ANE and runs coordinator eval.
