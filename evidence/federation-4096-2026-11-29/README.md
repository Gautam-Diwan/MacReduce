# Three-Mac packed int8 GPU federation — 4,096-line 25-round run, 29 November 2026

**Measured / exact scope:** one completed Flower/Tailscale GPU run on three physical Macs, run `dbb69adb-f856-49ed-9141-ce113f680347`, plan `implementation_sha256` `c7399197107bdb30c6d61538898fe63b259f04b18c6522e290350dd78579f328`, plan hash `26c2fade…`. Coordinator plus `m4-air-gpu` on the M4 Air 24 GB, `m4-pro-gpu` on the M4 Pro 16 GB, `m1-air-gpu` on the M1 Air 8 GB. Mode `gpu`, pinned `mlx-community/Qwen3-0.6B-4bit` revision `73e3e38d…`, WikiText-2 revision `b08601e0…`, first 4,096 training lines in disjoint IID shards packed into 512-token rows. Twenty-five rounds of 32 local AdamW steps (800 updates per client), warmup 300 then cosine to 1e-6, rank-8 LoRA scale 2, clip 1.0, seed 1, uniform weights 1/3, int8 g64 deltas with error feedback. Compute dtype: bfloat16 base on the M4s, float16 base on the M1; `grad_checkpoint: false` on all three; LoRA and AdamW float32. Coordinator-side evaluation: 40-batch validation subset every 5 rounds, full validation and test after round 25.

This is **not** the 12,288-line preset, not unequal-K, not GPU+ANE, and not a matched single-Mac packed rerun on this commit. Adapter, optimizer and delta tensors stay in gitignored `runs/federation-4096-2026-11-29/`. Hostnames in the coordinator Tailscale file are replaced with `self-m4-air`, `peer-m4-pro`, `peer-m1-air`; in the M1 file with `self-m1-air`, `peer-m4-air`, `peer-m4-pro`.

MLflow experiment `macreduce-federation` (local server on the Air, port 5050): coordinator `8cd7cdec…`, `m4-air-gpu` `66e9c8c5…`, `m4-pro-gpu` `0e5b2811…`. **No MLflow run exists for `m1-air-gpu`.** The M1 phase copy (`runs/federation-4096-2026-11-29/m1-air-gpu/data-4096/`) includes `worker.json`, `tailscale.jsonl`, and `keep_generations=2` dirs (`initial`, `round-000023`, `round-000024`). It does **not** include `system.jsonl`, `system-summary.json`, `residual.npz`, adapter tensors, or a terminal log. Hostnames in the M1 Tailscale file are replaced with `self-m1-air`, `peer-m4-air`, `peer-m4-pro`.

## Commands

```sh
uv run macreduce federation coordinator --mode gpu --host tailscale --data-size 4096 \
  --output runs/federation-4096-2026-11-29/coordinator
uv run macreduce federation worker --mode gpu --data-size 4096 \
  --client m4-air-gpu --output runs/federation-4096-2026-11-29/m4-air-gpu
# Pro: --client m4-pro-gpu ; M1: --client m1-air-gpu
```

`MACREDUCE_TRACKING_URI` and `MACREDUCE_FEDERATION_SERVER` were set on the Air. MLflow was started with `--allowed-hosts '*'` and `--cors-allowed-origins '*'` so MagicDNS UI origin was accepted (wildcard CORS; credentialed CORS disabled). That is a lab workaround, not the default `tracking-server` flags.

## Validity checks

Coordinator `state.json` version 25; Flower reported three results and zero failures every round. Every receipt has 16,384 tokens and finite loss. Wire `serialized_tensor_bytes` 5,827,584. Air, Pro, and M1 `worker.json` share run ID `dbb69adb…`, plan hash `26c2fade…`, data hash `fc4f0c8e…`, start hash `98518890…`, `optimizer_updates` 800, `cursor` 800, `prepared_version` 24. M1 last-round `compute_s`, `loss`, `encoded_bytes`, and `peak_memory_bytes` match the coordinator receipt exactly. M1 `compute_dtype` is `float16`; peak MLX memory on the M1 process is **2,263,290,082** bytes (same integer as both M4s). Round-000024 `trainer.json` reports `cursor` 800 / `updates` 800. No `residual.npz` in the copy (error-feedback tensors not retained). M1 Tailscale: 26 snapshots; path to the Air is `direct` on round-1 and round-3, `idle` otherwise, never `derp`; cumulative rx/tx to the Air after connect is ~152 / 156 MB. The Pro peer is `idle` in every M1 snapshot (M1 does not send FitRes to the Pro).

## Files (SHA-256)

| File | SHA-256 |
|---|---|
| [evaluations.jsonl](evaluations.jsonl) | `0dacbf5012bbb9202d8eadaaac431266934f419b425c5a76a08f91eefa8f97a9` |
| [rounds.jsonl](rounds.jsonl) | `27ac4ca18bacfc02ce3b8b91c588d48590005f07687089edaf4f969ec0e2520f` |
| [state-identity.json](state-identity.json) | `43ea16df224bcdff6ca656eb5f827bf779f953b67e77fd40e458e768ff9f645d` |
| [worker-m4-air.json](worker-m4-air.json) | `5935d53268d476be27ebda9b83d6f9e4db8a706f0a3b7cab61ae7e8a707efac2` |
| [worker-m4-pro.json](worker-m4-pro.json) | `b6980c41316456f1196669d8737ae22ee0ec8730f1e84c14ffdf65e87fc1ed2d` |
| [worker-m1-air.json](worker-m1-air.json) | `2046bbd1caea04911b6d23006419757fb64f61089de890a139e63571d8f7dbc6` |
| [tailscale-m1-air.jsonl](tailscale-m1-air.jsonl) | `ae55d0c5df12fd236fcd5dc0af64eba538dc0f747719946820ce6853d43c5b98` |
| [m1-round-000024-identity.json](m1-round-000024-identity.json) | `8234a351f3f29d618abd9da31d637083a06ab14ddcca68a9b94991ef4693e9c7` |
| [system-summary-m4-air.json](system-summary-m4-air.json) | `f53c9287eac3c7886316b7dcc1eb360c2c08ca18c0cc9f7d051a5846c3e71ed9` |
| [system-summary-m4-pro.json](system-summary-m4-pro.json) | `3977176d76bcd8fbf76e5a331c3000bf2845c3a892e83ec02c7b894f81ddfafa` |
| [tailscale-coordinator.jsonl](tailscale-coordinator.jsonl) | `ee9d7bc78ed893ceec8fc005c2e1b0162745c875e5fad54b7178daa0a2f5552d` |

Report: [wiki/experiments/2026-11-29-three-mac-4096-federation.md](../../wiki/experiments/2026-11-29-three-mac-4096-federation.md).
