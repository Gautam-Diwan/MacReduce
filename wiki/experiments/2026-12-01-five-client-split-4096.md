---
title: "Five-client packed int8 split federation, 4,096 lines, 25 rounds"
type: experiment
status: measured
updated: 2026-12-05
sources: []
---

# Five-client packed int8 split federation, 4,096 lines, 25 rounds

## Question and preregistered hypothesis

After a [six-client stall](2026-12-01-six-client-split-stall.md) (M1 ANE never initialized under system pressure), does `--mode split` with **five** Flower identities (GPU+ANE on each M4, GPU-only on the M1) complete the same 25×32 packed int8 recipe as [GPU FedAvg](2026-11-29-three-mac-4096-federation.md) with held-out perplexity no worse than GPU **25.10**? Falsify if a client fails to commit, or if full test is clearly worse than 25.10.

Compare also to [`gpu_ane`](2026-11-30-three-mac-gpu-ane-4096.md) test **28.17** and packed ANE local (GPU eval) **26.89**.

## Reproduction

America/New_York 2026-12-01 ~23:24–00:10 (25 rounds **45:45**) then ~17 min GPU full eval. Run `44ad985f-d773-4843-9673-6a8e82fa3a15`, plan hash `0a4208bf…`, `implementation_sha256` `5450afc4…`, `data_hash` `fc4f0c8e…`. Commands and redacted JSONL: [evidence/federation-split-5-2026-12-01](../../evidence/federation-split-5-2026-12-01/README.md). Tensors: `runs/federation-split-5/`.

Workers printed UNAVAILABLE until the coordinator listened (round-1 `join_s` **210 s**). Five ids: `m4-pro-gpu`, `m4-pro-ane`, `m4-air-gpu`, `m4-air-ane`, `m1-air-gpu`. Uniform **1/5** weights, five-way shards. Coordinator eval on GPU.

## Raw artifacts and validity checks

Coordinator `evaluations.jsonl` 8 rows (`device=gpu`); `rounds.jsonl` 25; version 25. Flower 5/0 every round. Tokens 16,384 per client per round. Wire `serialized_tensor_bytes` 5,827,584. Each worker `optimizer_updates` **800**, `cursor` 800, `prepared_version` 24. ANE clients: 802 forward/backward; retries Air **6323**, Pro **6473**. Test lines 533/563 truncated to 512 (same warning as GPU FedAvg).

## Results

### Quality (measured, GPU eval)

| Version | Split | split-5 ppl | GPU FedAvg 11-29 | gpu_ane 11-30 |
|---|---|---:|---:|---:|
| 0 | val 40 | 61.74 | 61.74 | 61.75 |
| 5 | val 40 | 26.47 | 26.24 | 28.35 |
| 10 | val 40 | 24.74 | 24.68 | 27.16 |
| 15 | val 40 | **24.66** | **23.93** | 26.41 |
| 20 | val 40 | 24.87 | 24.24 | 27.09 |
| 25 | val 40 | 25.04 | 24.25 | 27.12 |
| 25 | **full val** | **26.74** | **25.83** | **28.91** |
| 25 | **full test** | **26.04** | **25.10** | **28.17** |

Packed GPU local test **24.37**; packed 28-block ANE local (GPU eval) **26.89**.

### Systems (measured)

Barrier mean **99 s**. M1 mean compute **80.5 s** (min 77, max 90). Quiet M4 GPU ~27–32 s; Air GPU **61–64 s** on rounds that overlap coordinator subset eval (6, 11, 16, 21).

| Client | Mean compute | Peak MLX | RSS | ANE retries |
|---|---:|---:|---:|---:|
| M4 Pro GPU | 27.2 s | 2.26 GB | 0.98 GB | — |
| M4 Pro ANE | 33.9 s | **0.82 GB** | 2.79 GB | **6473** |
| M4 Air GPU | 37.7 s | 2.26 GB | 1.02 GB | — |
| M4 Air ANE | 40.2 s | **0.82 GB** | 1.94 GB | **6323** |
| M1 GPU | **80.5 s** | 1.36 GB (checkpointing) | 0.70 GB | — |

Tailscale at finish: Pro and M1 **direct** to the Air. M1 `system-summary`: mactop not on PATH. One mactop per Mac (Air GPU and Pro ANE recorded `shared`). Air ANE energy window 48.7 kJ (system-wide, includes coordinator/eval/MLflow).

## Interpretation and next step

**Supported:** five-client split **runs** and commits 25 rounds after dropping M1 ANE. GPU eval of that adapter is **worse** than GPU FedAvg (**+0.94** test ppl) and **better** than `gpu_ane` (**−2.13**). M4 28-block ANE is a viable Flower client (~34–40 s, 0.82 GB).

**Inferred:** 40% of FedAvg is 28-block ANE with ~8 cotangent retries per backward; five-way shards give each client less unique data than the three-client GPU run. The 26.04 result sits between GPU 25.10 and ANE-local 26.89.

**Not supported:** split as a quality upgrade over GPU FedAvg, or ANE as a barrier-time win (M1 GPU still sets ~80 s). Peak 256 was already the first ladder rung on this run (printed 64/16/4 are fallbacks). Sticky-peak 28-block ANE is **measured** ([three-Mac ane](2026-12-03-three-mac-ane-4096.md): M4 retries ~390, test 27.40). Do not restore M1 ANE as a second replica.

**12288 / unequal K:** `--mode split --heterogeneous` is **measured** 2026-12-05 (test **26.54**, worse than this 26.04; Air GPU extra K became the straggler). [report](2026-12-05-five-client-split-12288.md), [note](../research/heterogeneous-split-five.md).
