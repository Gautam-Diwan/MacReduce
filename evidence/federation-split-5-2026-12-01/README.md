# Five-client packed int8 split federation — 4,096-line 25-round run, 1–2 December 2026

**Measured / exact scope:** Flower/Tailscale `--mode split` with **five** identities (`m4-pro-gpu`, `m4-pro-ane`, `m4-air-gpu`, `m4-air-ane`, `m1-air-gpu`). Run `44ad985f-d773-4843-9673-6a8e82fa3a15`, plan hash `0a4208bf…`, `implementation_sha256` `5450afc4…`, `data_hash` `fc4f0c8e…` (same prefix as GPU FedAvg). Coordinator eval on **GPU**. M1 has no ANE client. Adapters stay in gitignored `runs/federation-split-5/`. Hostnames in copied JSONL are `self-m4-air` / `peer-m4-pro` / `peer-m1-air`. Synthesis: [wiki/experiments/2026-12-01-five-client-split-4096.md](../../wiki/experiments/2026-12-01-five-client-split-4096.md).

Flower 5 results, 0 failures, 25/25. Full test ppl **26.04**, full val **26.74**. ANE peak MLX **0.82 GB**; GPU **2.26 GB**; M1 GPU **1.36 GB** (checkpointing). ANE backward retries Air **6323**, Pro **6473**.

## Files (SHA-256)

| File | SHA-256 |
|---|---|
| [evaluations.jsonl](evaluations.jsonl) | `fb8873cf860191cc7490182cb166088db0fc394b8d4b56326cd4e1b45bff3ec0` |
| [rounds.jsonl](rounds.jsonl) | `7035e50a5e2700d99cdbeab21f3d0abe63aa0bb9f202a8a942cfe8b9d65a7d50` |
| [state-identity.json](state-identity.json) | `11410a7f461948416c7cbea0bb4c06839f11df7da6ba53a35501a948df833e53` |
| [worker-m4-air-gpu.json](worker-m4-air-gpu.json) | `877d459bcd24c4d0c94fd24b45cc7c4b2268791bc2d0a859d463ffd65c183d4f` |
| [worker-m4-air-ane.json](worker-m4-air-ane.json) | `61cdebdad8fe0b2da8991e3cd1015c427a8fc64b27e0879f7c5b81ad00e40b1b` |
| [worker-m4-pro-gpu.json](worker-m4-pro-gpu.json) | `dc54b5fdff451911ef4cdca0aed2ab64a93f0f5a018afd5b901daa73cd699c02` |
| [worker-m4-pro-ane.json](worker-m4-pro-ane.json) | `82f362dfdd03f0639d8972939d52efdfd059b645ec0b17872ba9a0310dcdc4f7` |
| [worker-m1-air-gpu.json](worker-m1-air-gpu.json) | `90eb1855ba79c2e86d069643d61c8d7414c34418f6521f7f70d253775d610e85` |
| [system-summary-m4-air-ane.json](system-summary-m4-air-ane.json) | `93f18393373557b936bfbd13b49af940f0ea9b4b2e7d56fd86c1b8ce47c8b6f8` |
| [system-summary-m4-air-gpu.json](system-summary-m4-air-gpu.json) | `0a0f10b643901933e57314474be7cf10df11b23aee585881683e983ce06f975e` |
| [system-summary-m4-pro-gpu.json](system-summary-m4-pro-gpu.json) | `e22c60cca2c16ea444195010da58ae26a368fc44e3cc48607b0380e6e8629d27` |
| [system-summary-m4-pro-ane.json](system-summary-m4-pro-ane.json) | `e2e05407082cb144ec9973002f525f2e8c1ce7316bde3a0b27b56e33f8eb707a` |
| [system-summary-m1-air-gpu.json](system-summary-m1-air-gpu.json) | `946c8a4175c54238cf78add38208ccd5b42c2347dbc0ca5f803e3c2c1945d6e1` |
| [tailscale-coordinator.jsonl](tailscale-coordinator.jsonl) | `208892739a5f80a72394d33d55a31db28a7cc787e0f8b44e9a6cc399e6bc502b` |
| [tailscale-m4-air-gpu.jsonl](tailscale-m4-air-gpu.jsonl) | `3d5d771185f69971415ea9eb2750b63d18d1f087345c1719182ee2c1b51704b1` |
| [tailscale-m4-air-ane.jsonl](tailscale-m4-air-ane.jsonl) | `acaccae38594c1821ddf74b9774a8dbe6f30cf03fd41dbbc4442e6bff50e10d1` |
| [tailscale-m4-pro-gpu.jsonl](tailscale-m4-pro-gpu.jsonl) | `666ba41afc95932d0a92800a0c1bdfa244123b5d135d5cee79114ba1b8e7a743` |
| [tailscale-m4-pro-ane.jsonl](tailscale-m4-pro-ane.jsonl) | `f966d08b293cdcc2a83967217dbd8b5a4a6fe1744450dbdb3140024b37ff7bfd` |
| [tailscale-m1-air-gpu.jsonl](tailscale-m1-air-gpu.jsonl) | `d2fa832580aaec2cbdc657823f9b857a6bcc5af933ba3d681f5fd0fa844b6642` |
