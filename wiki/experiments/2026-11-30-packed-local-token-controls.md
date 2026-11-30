---
title: "Packed single-Mac token-matched controls, 4,096 lines, 2026-11-30"
type: experiment
status: measured
updated: 2026-11-30
sources: ["S20", "S175"]
---

# Packed single-Mac token-matched controls, 4,096 lines, 2026-11-30

## Question and preregistered hypothesis

Does three-Mac FedAvg test ppl **25.10** look worse than the 800-step packed union (**24.37**) because (a) the union control saw **one third** of the train tokens, or (b) each federated client only sees **one IID shard**? Two one-Mac GPU runs, no Flower, no int8, no FedAvg, same eval splits as [2026-11-29](2026-11-29-three-mac-4096-federation.md) and [equal-step union](2026-11-30-packed-local-4096.md).

| Arm | Hypothesis if it beats FedAvg 25.10 | Falsification |
|---|---|---|
| `--control equal-tokens` | FedAvg is worse mainly because the 800-step union saw fewer tokens | 2,400 union steps finish **worse** than 25.10 or than 800 union steps |
| `--control one-shard` | FedAvg is worse because each Mac only sees a third of the text | Air shard alone is **worse** than FedAvg (other shards help) |

Cosine for `equal-tokens` is over **2,400** steps, not the 800-step schedule. Version 25 of that run is not a bit-identical replay of the equal-step control.

## Reproduction

America/New_York 2026-11-30 ~04:54–11:31. M4 Air 24 GB only. `implementation_sha256` `0beb8eba…`. Same `data_hash` `fc4f0c8e…` as federation.

```sh
uv run macreduce federation local --mode gpu --data-size 4096 \
  --control equal-tokens --client m4-air-gpu \
  --output runs/packed-local-4096-tokens
uv run macreduce federation local --mode gpu --data-size 4096 \
  --control one-shard --client m4-air-gpu \
  --output runs/packed-local-4096-air-shard
```

Raw: [tokens](../../evidence/packed-local-4096-tokens-2026-11-30/README.md), [Air shard](../../evidence/packed-local-4096-air-shard-2026-11-30/README.md). Tensors: gitignored `runs/`.

## Raw artifacts and validity checks

`equal-tokens`: 75/75, 813 rows, 4,096 lines, MLflow `c3fb4786…` 154/0. `one-shard`: 25/25, **272** rows, **1,365** lines, MLflow `505aac7e…` 54/0. Every round 16,384 tokens, finite loss. Val/test `split_sha256` match 2026-11-29 (`5da6a87d…` / `4e2644a1…`). v0 subset ppl **61.74** on both. Test sequences 533 and 563 truncated to 512. Full test only at the last version; `equal-tokens` has **no** full test at version 25. `one-shard` is the Air third only.

## Results

### Full splits (measured)

| Arm | Steps | Train tokens | Full val | **Full test** |
|---|---:|---:|---:|---:|
| Union `equal-steps` | 800 | 409,600 | 25.20 | **24.37** |
| Three-Mac FedAvg | 800 × 3 | 1,228,800 | 25.83 | **25.10** |
| Union `equal-tokens` | 2,400 | 1,228,800 | 26.52 | **25.80** |
| Air `one-shard` | 800 | 409,600 | 28.41 | **27.55** |

### Subset val, 40 batches (measured)

| Version | Union 800 | FedAvg | Union 2,400 | Air shard |
|---|---:|---:|---:|---:|
| 0 | 61.74 | 61.74 | 61.74 | 61.74 |
| 5 | 27.11 | 26.24 | 27.11 | 26.52 |
| 10 | 25.08 | 24.68 | 25.08 | 25.61 |
| 15 | 24.11 | **23.93** | 24.15 | **24.68** |
| 20 | 23.77 | 24.24 | 23.86 | 26.48 |
| 25 | **23.70** | 24.25 | **23.59** | 26.47 |
| 50 | — | — | 23.87 | — |
| 75 | — | — | 24.99 | — |

`equal-tokens` subset best at v25 then rose (v55 24.68, v75 24.99). Train loss at v75 was 2.27. GPU compute 2,905 s (tokens) and 938 s (shard).

**Inferred:** extra union tokens **overfit**; matched-token centralized is not better than FedAvg. One Air shard without the other Macs is **+2.45** test ppl vs FedAvg, so averaging three shards **helps**. The remaining FedAvg cost vs seeing the union in one AdamW is still **+0.73** at 800 steps. Cosine length differs for the 2,400-step arm.

## Interpretation and next step

Keep 800 packed union steps as the packed recipe. Do not treat 2,400 union steps as a better baseline. Next: K in {8,16,32} at that 800-step budget, or `--data-size 12288`. Optional: full eval of `adapter-000025` in `runs/packed-local-4096-tokens/` (not done). Do not overwrite these folders or the 11-29 / equal-step folders.
