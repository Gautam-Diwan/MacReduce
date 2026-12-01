# Three-Mac packed int8 GPU+ANE federation — 4,096-line 25-round run, 30 November 2026

**Measured / exact scope:** one completed Flower/Tailscale `--mode gpu_ane` run on three physical Macs, run `fe586ab7-60d9-4d69-8a1f-d7825ade84df`, plan hash `c2585392…`, `implementation_sha256` `258a8b62…`. Coordinator plus `m4-air-gpu_ane` on the M4 Air 24 GB; `m4-pro-gpu_ane` on the M4 Pro 16 GB; `m1-air-gpu_ane` on the M1 Air 8 GB. Each client: GPU 4-bit QLoRA on blocks 0–26, block 27 on the Neural Engine (`suffix_layers=1`, mask `0x4`). Compute dtype float16 on every engine client. `ane_compress` int8 on the M4s, int4 on the M1. Same packed int8 recipe as the [2026-11-29 GPU run](../federation-4096-2026-11-29/README.md) (`data_hash` `fc4f0c8e…`). Coordinator evaluation on **GPU** (40-batch val subset every 5 rounds; full val + test after round 25).

This is **not** `--mode ane` (28 engine blocks), not `--mode split`, not `--data-size 12288`. Adapter/optimizer tensors stay in gitignored `runs/federation-gpu-ane/`. Tailscale hostnames in the copied JSONL are replaced with `self-m4-air` / `peer-m4-air`, `self-m4-pro` / `peer-m4-pro`, `self-m1-air` / `peer-m1-air`.

MLflow experiment `macreduce-federation`: coordinator `117ebeae…`, `m4-air-gpu_ane` `8a663dd7…`. All three workers have `system.jsonl` and `steps.jsonl` in the run tree.

## Commands

```sh
uv run macreduce federation coordinator --mode gpu_ane --host tailscale --data-size 4096 \
  --output runs/federation-gpu-ane/coordinator
uv run macreduce federation worker --mode gpu_ane --data-size 4096 \
  --client m4-air-gpu_ane --output runs/federation-gpu-ane/m4-air-gpu_ane
# Pro: --client m4-pro-gpu_ane ; M1: --client m1-air-gpu_ane
```

## Validity checks

Coordinator `state.json` version 25; Flower 3 results, 0 failures every round. Tokens 16,384 per client per round. Wire `serialized_tensor_bytes` 5,827,584. All three `worker.json` share run ID, plan hash, data hash; `optimizer_updates` 800, `cursor` 800, `prepared_version` 24, `forward_calls` 802, `backward_calls` 802. Backward retries: M1 **0**, M4 Air **1504**, M4 Pro **1517**. Peak MLX bytes **4,302,963,210** (Air/Pro) / **4,303,356,426** (M1); RSS 0.90 / 1.48 / 2.14 GB. `on_ac_power` 1 on all system samples.

## Files (SHA-256)

| File | SHA-256 |
|---|---|
| [evaluations.jsonl](evaluations.jsonl) | `de9da8300997cdd71865dff6991bd0425f24252d5ed922519dfe475c1ef048a0` |
| [rounds.jsonl](rounds.jsonl) | `4b25e4bc03ce098a037659c6edf7d7569ebfe22e226ee9b08a34934b94c00a2f` |
| [state-identity.json](state-identity.json) | `f0b00d6bc5db100976c56b70182aead04f7f0cf25e537f2e8bf419453a6bfc38` |
| [worker-m4-air.json](worker-m4-air.json) | `44dc43d64076f281c98a82c7f6ef65b0904e5c4f0442bbdd0ef7c839baae52a2` |
| [worker-m4-pro.json](worker-m4-pro.json) | `ed0e2d16c87bea3b18c17a2f70163f6372dc59684d1277de53d3d0e43a018fda` |
| [worker-m1-air.json](worker-m1-air.json) | `36997942fc3fc82ecd9be82ea6bab83bfbbf8dc285cf6fa58c137871402aa776` |
| [system-summary-m4-air.json](system-summary-m4-air.json) | `884b828a9f5c12fed83a42bff3c402298a0c48ec73472e483c749e2d800656bd` |
| [system-summary-m4-pro.json](system-summary-m4-pro.json) | `1494678a013150ae8c6ed50847b2facfce3af05becea24fb4092bcbe434b1719` |
| [system-summary-m1-air.json](system-summary-m1-air.json) | `d357af5a31f2b5272a559934493f8eaba593af6f3ce1c18c3fdb9c7f6b9f1ac4` |
| [tailscale-coordinator.jsonl](tailscale-coordinator.jsonl) | `27be36ab060112f1411f560c94fc96ad500e4b189770f761d2f2123f2ee832ba` |
| [tailscale-m4-air.jsonl](tailscale-m4-air.jsonl) | `6b8d3bc627a31392d7858ccd1edea7fb5b12bd99dcae7755e016ed6847f144b0` |
| [tailscale-m4-pro.jsonl](tailscale-m4-pro.jsonl) | `d216507a57a980402ec7636d6e503bea90b576d79678169d42b7a366eade893a` |
| [tailscale-m1-air.jsonl](tailscale-m1-air.jsonl) | `71a0575c854374bdbff84c5ac6dc041df361bfb1ccfa59ac18dd8c781e5b84ed` |
