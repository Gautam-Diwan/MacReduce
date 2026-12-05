# Five-client packed int8 split federation — 12,288-line heterogeneous K+shards, 4–5 December 2026

**Measured / exact scope:** Flower/Tailscale `--mode split --data-size 12288 --heterogeneous`. Five identities (`m4-pro-gpu` K=96, `m4-pro-ane` K=32, `m4-air-gpu` K=80 quiet / **32** on rounds 1,11,21,…, `m4-air-ane` K=32, `m1-air-gpu` K=32). FedNova, shards ∝ quiet K (pᵢ **35.3 / 11.8 / 29.4 / 11.8 / 11.8%**). Run `b8d05237-0272-42a4-80ca-9fd45ad293e5`, plan hash `9dc4e4d12a194b83…`, `data_hash` `27a801a02f80ef76…`. Coordinator eval on **GPU**. Adapters stay in gitignored `runs/federation-split-5-12288-k-shards/`. Hostnames in copied JSONL are `self-m4-air` / `peer-m4-pro` / `peer-m1-air`. Synthesis: [wiki/experiments/2026-12-05-five-client-split-12288.md](../../wiki/experiments/2026-12-05-five-client-split-12288.md).

Flower 5 results, 0 failures, 80/80. Full test ppl **26.54**, full val **27.20**, subset best v10 **23.29**. Wall **3:08:31** then ~23 min finish eval. This Air copy has **no Pro worker trees**; Pro compute is in coordinator `rounds.jsonl` only.

## Files (SHA-256)

| File | SHA-256 |
|---|---|
| [evaluations.jsonl](evaluations.jsonl) | `1417fdc5be28fd16b7791c958f0e185a0d1cda4639e9e723e9fd2f08375f6430` |
| [rounds.jsonl](rounds.jsonl) | `6659d51b90926603ae05c0ebe8d979434c56552e33227b51ec5a3cc3fac7242b` |
| [state-identity.json](state-identity.json) | `6898aef0b4a0e6a4aaa89aeffe24584a755fe629439f0b43be3fe53a1147d984` |
| [worker-m4-air-gpu.json](worker-m4-air-gpu.json) | `3ebe69511543e6ca5e374085944f1ebd9a199b9010fc8d67a493d78f8d1a28ea` |
| [worker-m4-air-ane.json](worker-m4-air-ane.json) | `2a2b6d9e0c13f3dc054a57a49e8af19064168ff78f4be6491aa045a7250f6fda` |
| [worker-m1-air-gpu.json](worker-m1-air-gpu.json) | `f4489c67b387a3321258a239a52e12ecfa51beb19abaa7eb2a8d41125f9794c0` |
| [system-summary-m4-air-gpu.json](system-summary-m4-air-gpu.json) | `a7c8adfc521c36f4b80aa4874d97a3fbfa9771cfe11b5492a20d3ce8b77ecb4e` |
| [system-summary-m4-air-ane.json](system-summary-m4-air-ane.json) | `8d86252ce01cd64384d57a1c6477e5a760022c9f9e7df7d372d70455d7e043c5` |
| [system-summary-m1-air-gpu.json](system-summary-m1-air-gpu.json) | `6067cc31a4102ba4f4303b5cad669044a9b45bf10b4f3b1a0ccd047078a1e549` |
| [tailscale.jsonl](tailscale.jsonl) | `701f51a8b5c81a4eb9078254aeff6139cd79279f243a21299d00beec1e337165` |
| [tailscale-m4-air-gpu.jsonl](tailscale-m4-air-gpu.jsonl) | `0a0071ce82d3ba509382f8adf05d602e081f5bd2f40db7c2d5532c75a2891ab2` |
| [tailscale-m4-air-ane.jsonl](tailscale-m4-air-ane.jsonl) | `280528d4d75ae5d3f87d9207ab2c0b857f09733038b607e1eee980d8a008f133` |
| [tailscale-m1-air-gpu.jsonl](tailscale-m1-air-gpu.jsonl) | `cb73d4296bdbba8b601e976d7541b2a4c06df76ce98e3b02d8fcea4abf724cb9` |
