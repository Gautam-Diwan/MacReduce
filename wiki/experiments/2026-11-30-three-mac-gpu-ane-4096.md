---
title: "Three-Mac packed int8 GPU+ANE federation, 4,096 lines, 25 rounds"
type: experiment
status: measured
updated: 2026-12-01
sources: ["S57", "S94"]
---

# Three-Mac packed int8 GPU+ANE federation, 4,096 lines, 25 rounds

## Question and preregistered hypothesis

Does the [0006](../decisions/0006-three-mac-gpu-ane-and-split.md) `gpu_ane` cohort (one process per Mac: blocks 0–26 GPU 4-bit, block 27 on the Neural Engine) complete the same 25×32 packed int8 recipe as the [2026-11-29 GPU run](2026-11-29-three-mac-4096-federation.md) with held-out perplexity no worse than GPU FedAvg **25.10**? Falsify if full test is clearly worse, or if a client cannot commit.

Fixed: 3/3 results every round, int8 ~5.83 MB, GPU coordinator eval, chip-native `ane_compress`. Quality compared to GPU FedAvg 25.10, packed GPU local 24.37, and packed ANE local (GPU eval) 26.89.

## Reproduction

America/New_York 2026-11-30 ~22:42–23:33 (25 rounds ~51 min) then ~16 min GPU full eval. Run `fe586ab7-60d9-4d69-8a1f-d7825ade84df`, plan hash `c2585392…`, `implementation_sha256` `258a8b62…`, `data_hash` `fc4f0c8e…` (same prefix as GPU FedAvg). Commands and redacted JSONL: [evidence/federation-gpu-ane-2026-11-30](../../evidence/federation-gpu-ane-2026-11-30/README.md). Tensors: `runs/federation-gpu-ane/`.

MLflow: coordinator `117ebeae…`, Air worker `8a663dd7…` (355/0). All three Macs on AC. Air worker retried UNAVAILABLE until the coordinator listened (join **118 s** round 1, then 0).

## Raw artifacts and validity checks

Coordinator `evaluations.jsonl` 8 rows (`device=gpu`); `rounds.jsonl` 25; version 25. Flower 3/0 every round. Each worker: 802 ANE forward and backward, 800 AdamW updates. Test lines 533/563 truncated to 512 (same warning as GPU FedAvg).

## Results

### Quality (measured, GPU eval)

| Version | Split | gpu_ane ppl | GPU FedAvg 11-29 |
|---|---|---:|---:|
| 0 | val 40 | 61.75 | 61.74 |
| 5 | val 40 | 28.35 | 26.24 |
| 10 | val 40 | 27.16 | 24.68 |
| 15 | val 40 | **26.41** | **23.93** |
| 20 | val 40 | 27.09 | 24.24 |
| 25 | val 40 | 27.12 | 24.25 |
| 25 | **full val** | **28.91** | **25.83** |
| 25 | **full test** | **28.17** | **25.10** |

Packed GPU local test **24.37**; packed 28-block ANE local (GPU eval) **26.89**. gpu_ane FedAvg is **+3.07** test ppl vs GPU FedAvg.

### Systems (measured)

Mean compute: M1 **96 s** (min 82, max 183), Air **32 s** (quiet ~26 s; 62 s when overlapping GPU subset eval), Pro **25 s**. Barrier mean **116 s**. Quiet M1 ~3.3× Pro. GPU-only M1 last round was **70 s** / peak **2.26 GB**; gpu_ane last round **87 s** / peak **4.30 GB**.

| Client | compress | ANE retries | Peak MLX | RSS | Swap (system) | ANE W (mactop mean) |
|---|---|---:|---:|---:|---:|---:|
| M1 | int4 | **0** | 4.30 GB | 0.90 GB | ~6 GB | **0.00** (no samples ≠ no engine) |
| M4 Air | int8 | **1504** | 4.30 GB | 1.48 GB | ~17 GB | 0.03 (in-round ~0.09) |
| M4 Pro | int8 | **1517** | 4.30 GB | 2.14 GB | ~10 GB | 0.03 (in-round ~0.09) |

M1 round 6 **183 s** includes one **51.9 s** step (swap hitch), not a 7× architecture tax. M1 system RAM ~7.5 / 8 GB. Energy window sums (24/25 rounds; round 1 null): M1 27.4 kJ, Air 21.8 kJ, Pro 19.3 kJ. Air *system* 41.4 kJ includes coordinator + eval + MLflow.

Tailscale at finish: M1→Air **direct**, Pro→Air **direct**, Pro↔M1 **idle**. ~160 MB rx/tx to the Air per worker.

## Interpretation and next step

**Supported:** three-Mac `gpu_ane` **runs** and commits 25 rounds, including 8 GB M1 with swap. Chip-native compress matched [0006](../decisions/0006-three-mac-gpu-ane-and-split.md). GPU eval of that adapter is **worse** than GPU FedAvg.

**Inferred:** M4 one-block cotangent retries (~1.9 per backward) vs M1 **0** retries mean the global average mixes a damaged M4 suffix with a clean M1 suffix. That plus FedAvg explains 28.17 vs local 28-block ANE 26.89.

**Not supported:** ANE as a quality or M1-throughput win in combined mode. **Next:** start the one-block ladder at peak 256 before another gpu_ane cohort. Split on the M1 is more memory, not less.
