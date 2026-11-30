# Packed single-Mac 4,096-line control — 2,400 union steps, 30 November 2026

**Measured / exact scope:** one GPU process on the M4 Air 24 GB. Command `macreduce federation local --mode gpu --data-size 4096 --control equal-tokens --client m4-air-gpu --output runs/packed-local-4096-tokens`. Run `6583f8e5-6223-4f61-b2d0-8ad283a90055`, plan hash `ffe9c848…`, `implementation_sha256` `0beb8eba…`, `data_hash` `fc4f0c8e…` (same prefix fingerprint as the 2026-11-29 federated run). Partition **full**: 4,096 lines, **813** packed rows, 75 × 32 = **2,400** AdamW steps (1,228,800 tokens). No Flower, no int8, no FedAvg. Cosine is over 2,400 steps (not the 800-step schedule). MLflow `c3fb4786e3fa49a1b38fd055e420de2a` (154 sends, 0 failed). GPU compute **2,905 s**. Full val ppl **26.52**, full test **25.80**. Subset best at version 25 (800 steps, ppl **23.59**), then rose.

Adapters stay in gitignored `runs/packed-local-4096-tokens/`.

## Files (SHA-256)

| File | SHA-256 |
|---|---|
| [evaluations.jsonl](evaluations.jsonl) | `2a73561de25c4d5dd50f1111491112faaca76d3d1f8fe9bc617e4d5f48527ac6` |
| [rounds.jsonl](rounds.jsonl) | `573232ba39b74b8684811a444febb4615b07cc0be93bb1583311b59b83142ce3` |
| [state-identity.json](state-identity.json) | `230985cc21f974cb18fb0dde626bc4bd6b61cef0bd72a5ba2000b493a117c7bf` |

Report: [wiki/experiments/2026-11-30-packed-local-token-controls.md](../../wiki/experiments/2026-11-30-packed-local-token-controls.md).
