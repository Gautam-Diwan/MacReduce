# M1 Air int8 federation worker records — 28 November 2026

Inspected scope: local `runs/federation-gpu-int8/m1-air-gpu/` JSON metadata and Tailscale snapshots, plus later-session terminal output supplied in the workspace. Current checkout at collection: `87237d33ad372807668c07e2d02e07ad2ee9551f`; the precise execution revision and complete run-time config were not independently captured.

## Retained files

- [worker.json](worker.json): verbatim final worker receipt, run `9c70a741-8237-4a1b-96f7-bdc66ef4d817`.
- [initial/trainer.json](initial/trainer.json), [round-000001/trainer.json](round-000001/trainer.json), [round-000002/trainer.json](round-000002/trainer.json): verbatim trainer metadata. The round-000000 directory was not present at collection; no missing record was reconstructed.
- [tailscale.jsonl](tailscale.jsonl): all four snapshots, retaining timestamps, paths and byte counters. Self renamed `m1-air`; peer hostnames replaced with stable `peer-N` labels. Counters are snapshots, not isolated training traffic measurements.
- [worker-terminal.txt](worker-terminal.txt): user-provided later-session excerpt showing rounds 2–3 and clean shutdown. Machine names are anonymized. Startup and round-1 output are absent; the excerpt has no run ID. Final-round metrics match worker.json.

## Observations and limits

The final worker prepared start version 2 (third round), with 24 cumulative optimizer updates and sampler cursor 24. Its final-round receipt reports 4,096 tokens, local training loss 3.2866193652153015, 23.212717332993634 s compute, 1,356,240,114 peak-memory bytes, and 6,049,646 encoded bytes. Placement is GPU/float16 compute; wire is int8 and sequences are packed. Checkpoint optimizer dtype entries are float32 and uint64. These are worker-reported measurements, not held-out perplexity or independent hardware attribution.

The retained terminal excerpt reports round-2 loss 3.4902 / compute 33.3 s and round-3 loss 3.2866 / compute 23.2 s, with 4,096 tokens, 6,049,646 encoded bytes and 1.36 GB reported peak memory each round. It ends with a coordinator disconnect instruction and normal session completion. Earlier conversation-reported failed attempts are not included in this excerpt and must not be conflated with these results. No coordinator artifacts were available in this selected run directory; global commits, other clients' completion, speedup, convergence and energy remain unverified. No training was rerun for this collection.

Model/adapter/optimizer tensors, delta/residual payloads, credentials, datasets, private paths and original peer names are excluded. Original run files are unchanged.

## Reproduction context

User-reported worker command, address redacted:

```sh
uv run macreduce federation worker --mode gpu \
  --server COORDINATOR_TAILSCALE_IPV4:8765 --client m1-air-gpu \
  --output runs/federation-gpu-int8/m1-air-gpu
```

The receipt preserves plan/data/start/delta hashes. Full run-time recipe, hardware/OS telemetry, dependency manifest and coordinator state are not retained here; the command alone is insufficient for exact reproduction.

## SHA-256 of unchanged metadata copies

- `worker.json`: `e5889174196769f886343ba0da238d59e9f63fd8c1da39ff6fe3493839811bdf`
- `initial/trainer.json`: `12d876539aeffa6cc611d0f74ff2bd533a21b182a5c6adfbf6092fb4c1a3cb6f`
- `round-000001/trainer.json`: `8e0384a71b56dbcacb193f32b1fa4849e73fb166adf5ceae852de7f8cabb9efd`
- `round-000002/trainer.json`: `a8fbb68e89e6562fbe990ab08c06f7e40398acb15e5561870ab620ff3a40965d`
