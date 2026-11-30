# Packed single-Mac 4,096-line control — 800 steps, no FedAvg, 30 November 2026

**Measured / exact scope:** one GPU process on the M4 Air 24 GB. Command `macreduce federation local --mode gpu --data-size 4096 --client m4-air-gpu --output runs/packed-local-4096`. Run `66aeb2b4-0e1e-4be3-ae6d-b0cddd7a9c7a`, plan hash `96a7a647…`, `implementation_sha256` `9e3ea6e0…`, `data_hash` `fc4f0c8e…` (same WikiText-2 prefix fingerprint as the 2026-11-29 federated run). Partition **full**: 4,096 lines packed as one 512-token stream (**813 rows**), 25 × 32 = **800** AdamW steps, no Flower, no int8 wire, no averaging. Compute dtype bfloat16 base; LoRA and AdamW float32; compile on; seed 1; warmup 300 then cosine. Evaluation: 40-batch val subset every 5 versions, full val (307 batches) and test (361) after version 25. MLflow `macreduce-federation` run `cbe1be5382bc42e598ec72aecdb389ac` (54 sends, 0 failed).

This is **equal steps**, not equal tokens, versus three-Mac FedAvg (409,600 vs 1,228,800 train tokens). Adapters stay in gitignored `runs/packed-local-4096/`.

## Validity

`state.json` version 25, `kind: centralized`. Every round 16,384 tokens, finite loss, `optimizer_updates` 800. Val/test `split_sha256` match the 2026-11-29 federated evaluations.

## Files (SHA-256)

| File | SHA-256 |
|---|---|
| [evaluations.jsonl](evaluations.jsonl) | `d89eb0569aa95fd011020a773a3d6b551d9d65aba3e56f5d18c86c0816104fcc` |
| [rounds.jsonl](rounds.jsonl) | `6321afe07e511da5338dcc0ad55cb8644ad02f962d6c81e06c36b1640a42b405` |
| [state-identity.json](state-identity.json) | `600aa603c55c44419c8d39d7a8d100561df837351fdb7eda52a2f83c4c639566` |

Report: [wiki/experiments/2026-11-30-packed-local-4096.md](../../wiki/experiments/2026-11-30-packed-local-4096.md).
