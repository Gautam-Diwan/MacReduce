# Three-Mac packed int8 ANE-only federation — 4,096-line 25-round run, 2–3 December 2026

**Measured / exact scope:** Flower/Tailscale `--mode ane` with three identities (`m4-pro-ane`, `m4-air-ane`, `m1-air-ane`). All 28 decoder blocks on the Neural Engine; embedding, head, loss, AdamW on GPU/MLX. Run `9e86b483-e321-48f7-80e4-12144ee64f99`, plan hash `8dbca5d5…`, `implementation_sha256` `b21b84a7…`, `data_hash` `fc4f0c8e…` (same prefix as GPU FedAvg). Coordinator eval on **GPU**. Adapters stay in gitignored `runs/federation-ane/`. Hostnames in copied JSONL are `self-m4-air` / `peer-m4-pro` / `peer-m1-air`. Synthesis: [wiki/experiments/2026-12-03-three-mac-ane-4096.md](../../wiki/experiments/2026-12-03-three-mac-ane-4096.md).

Flower 3 results, 0 failures, 25/25. Full test ppl **27.40**, full val **28.37**. Peak MLX **0.82 GB** on all three. Backward retries Air **387**, Pro **389**, M1 **486**. M1 train loss stayed ~10–12; M4s fell ~3.9→3.0. M1 `sys_power_ane_w` is **0.0** every round (missing series, not a measured zero of engine work).

## Files (SHA-256)

| File | SHA-256 |
|---|---|
| [evaluations.jsonl](evaluations.jsonl) | `54d7941a142955519e07e8105a45f729f641318df1a87d1a1cfeaf9b5329a795` |
| [rounds.jsonl](rounds.jsonl) | `80e59ca9703c3b45237772b43f9aa173a2c0eae4d816e11c93fbe9f05bbd440a` |
| [state-identity.json](state-identity.json) | `efe160994c452fce34342181b7e633403204afcac29a5cc0c7b1f70f97bb49e6` |
| [worker-m4-air-ane.json](worker-m4-air-ane.json) | `830a1a3ee3ccecb607064a562d9b9c87f34ee427e4b3a390997690e5887947ce` |
| [worker-m4-pro-ane.json](worker-m4-pro-ane.json) | `dce5e5d37f358732638e1df8d8ba29a745574b7795b601431d325a1b052fe58a` |
| [worker-m1-air-ane.json](worker-m1-air-ane.json) | `33d0bb46296bf13375ba2341b2a0826e882bbed785864c258023cf4cca8ac96b` |
| [system-summary-m4-air-ane.json](system-summary-m4-air-ane.json) | `2092e9d7b28e0871499f48b59f0a63b3ebcc54479ddff2056815ebba5f5f3a2b` |
| [system-summary-m4-pro-ane.json](system-summary-m4-pro-ane.json) | `33a3028ca3be0a18f54d30abcaf7cddf9d8187883b542512b1df0381400bb0c9` |
| [system-summary-m1-air-ane.json](system-summary-m1-air-ane.json) | `53b0f81dd0aef051ed4c03cd8dfe52fb97c6f853d5ca7c0b415753f35891393b` |
| [tailscale-coordinator.jsonl](tailscale-coordinator.jsonl) | `ae1fd8c36e41ea2598f28067328fca96ab120205d87571da7f822bdccd2e2047` |
| [tailscale-m4-air-ane.jsonl](tailscale-m4-air-ane.jsonl) | `b3b4b92709fb738ef146c636a57ab731602075efbf713858dbc1728e0af68ed2` |
| [tailscale-m4-pro-ane.jsonl](tailscale-m4-pro-ane.jsonl) | `d1c7bdde580a331a501ff3b47eb657c5dc7f9bc65108e3360f434360aaf9c4d9` |
| [tailscale-m1-air-ane.jsonl](tailscale-m1-air-ane.jsonl) | `3417e555f1c8cd44cde5730ea12ac506de456e2beca1bfba44f93f39c5142f0b` |
