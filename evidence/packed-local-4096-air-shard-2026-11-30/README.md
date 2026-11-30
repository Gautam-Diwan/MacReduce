# Packed single-Mac Air-shard control — 800 steps, 30 November 2026

**Measured / exact scope:** one GPU process on the M4 Air 24 GB. Command `macreduce federation local --mode gpu --data-size 4096 --control one-shard --client m4-air-gpu --output runs/packed-local-4096-air-shard`. Run `34a8486e-db19-4cfa-982e-1d71a910ce80`, plan hash `0a9280fd…`, `implementation_sha256` `0beb8eba…`, `data_hash` `fc4f0c8e…`. Partition **federated**: **1,365** lines, **272** packed rows (Air IID third), 25 × 32 = **800** AdamW steps (409,600 tokens). No Flower, no int8, no averaging of the other shards. MLflow `505aac7e638a42fa8dbd06599eb93a99` (54 sends, 0 failed). GPU compute **938 s**. Full val ppl **28.41**, full test **27.55**.

Adapters stay in gitignored `runs/packed-local-4096-air-shard/`. This is the Air shard only, not Pro or M1.

## Files (SHA-256)

| File | SHA-256 |
|---|---|
| [evaluations.jsonl](evaluations.jsonl) | `1f95a97f043187825403bc5c25b4eb8247774ba7512225cf2b27cb4f0bd6c60d` |
| [rounds.jsonl](rounds.jsonl) | `edc363a30fc0bf19fea4ae2c26d89ccd5b9dc62df9551a006ee325e8d09feeee` |
| [state-identity.json](state-identity.json) | `64843be3e2d250d7e97e7ac4888f5f1545287861dd0c80de2d64587ddd624905` |

Report: [wiki/experiments/2026-11-30-packed-local-token-controls.md](../../wiki/experiments/2026-11-30-packed-local-token-controls.md).
