# Three-Mac packed int8 GPU federation — 28 November 2026

**Measured / exact scope:** one completed Flower/Tailscale GPU run on three physical Macs, run `9c70a741-8237-4a1b-96f7-bdc66ef4d817`, code `87237d3` (`implementation_sha256` `1e80d16c…`). Coordinator plus `m4-air-gpu` on the M4 Air 24 GB, `m4-pro-gpu` on the M4 Pro 16 GB, `m1-air-gpu` on the M1 Air 8 GB. Mode `gpu`, pinned `mlx-community/Qwen3-0.6B-4bit` revision `73e3e38d…`, rank-8 LoRA (392 tensors, 5,046,272 parameters), first 4,096 WikiText-2 lines in disjoint IID shards packed into 512-token rows. Three rounds of eight local AdamW steps, constant lr 1e-4, uniform weights 1/3, int8 g64 deltas with error feedback. Compute dtype: bfloat16 base on the M4s, float16 base on the M1 with gradient checkpointing; LoRA weights and AdamW are float32 on all three.

This is **not** a three-epoch curve. No validation or test perplexity was computed. It is not an energy or speedup study. Adapter, optimizer and delta tensors stay in gitignored `runs/federation-gpu-int8/`.

## Commands

```sh
uv run macreduce federation coordinator --mode gpu --host tailscale \
  --output runs/federation-gpu-int8/coordinator
uv run macreduce federation worker --mode gpu \
  --server COORDINATOR_TAILSCALE_IPV4:8765 --client m4-air-gpu \
  --output runs/federation-gpu-int8/m4-air-gpu
# Pro: --client m4-pro-gpu ; M1: --client m1-air-gpu
```

## Validity checks

Coordinator `state.json`, both M4 `worker.json` files and the [M1 worker record](../tailscale-federation-2026-11-28-m1-int8/README.md) share the run ID and plan hash. Coordinator version 3; Flower reported three results and zero failures for each committed round. Every receipt has 4,096 tokens and finite loss. Preflight (two real optimizer updates, then rollback) passed on all three before joining.

## Per-round measurements (coordinator `rounds.jsonl`)

| Round | Commit (UTC) | Wait for slowest | Join + hello | M1 compute | Air compute | Pro compute | Not compute* |
|---|---|---|---|---|---|---|---|
| 1 | 04:17:15 | 61.6 s | 15.6 s | 37.2 s | 7.3 s | 5.4 s | 23.5 s |
| 2 | 04:18:08 | 52.0 s | 0.2 s | 33.3 s | 7.6 s | 5.0 s | 18.2 s |
| 3 | 04:18:48 | 39.5 s | 0.2 s | 23.2 s | 6.1 s | 5.0 s | 15.9 s |

\*Wait minus the M1's compute and encode. It holds the adapter download to the M1, the M1's checkpoint writes, the upload and Flower overhead. These logs cannot split it further.

- Payload per update: `serialized_tensor_bytes` 5,827,584 (int8), against 20,235,264 fp32 on [2026-11-24](../tailscale-federation-2026-11-24/README.md): 3.47× smaller. Tailscale peer counters grew about 6.4 MB each way per peer per round.
- Peak MLX memory: 2.26 GB on each M4, 1.36 GB on the M1 (checkpointing on).
- Throughput: M1 110–177 target tok/s; M4 Air 540–670; M4 Pro 760–820.
- Local training loss, mean of three clients: 3.66, 3.48, 3.36. Different batches each round; not a held-out metric.
- Tailscale: both peers `direct` at every round snapshot and at finish. At listen time the Pro was `idle`.

## Earlier attempts the same night (not committed)

Reported in operator terminals; coordinator directories were reused, so only terminal text remains. Run `e28e9769…` and run `d572756d…`: both M4s finished round 1 (Air 7.6 s and 6.0 s, 6,049,646 encoded bytes), and the M1 raised `nonfinite local update` (second attempt: `step 2/8 loss=nan tokens=512`). The coordinator refused the two-client average both times, as designed. Cause, reproduced on the Air with the M1 config: float16 LoRA weights and AdamW state; AdamW eps 1e-8 rounds to zero in float16, so the second update divided zero by zero. Fixed in `87237d3`. See the [Pro terminal](worker-m4-pro-terminal.txt).

## Unknown (not zero)

Validation/test perplexity; behaviour over an hour (heat, path changes); why M1 compute fell from 37 s to 23 s; the split of the 16–24 s non-compute time; energy; `gpu_ane` and `split`.

## Files

- [rounds.jsonl](rounds.jsonl): per-round wait, hello, per-client tokens, loss, compute, encode, bytes, peak memory, dtype and Tailscale snapshot. Hostnames anonymized.
- [summary.json](summary.json): plan, hashes, coordinator receipts, SHA-256 of each committed adapter.
- [workers.json](workers.json): final M4 `worker.json` receipts.
- [tailscale-coordinator.jsonl](tailscale-coordinator.jsonl), [tailscale-m4-air-worker.jsonl](tailscale-m4-air-worker.jsonl), [tailscale-m4-pro-worker.jsonl](tailscale-m4-pro-worker.jsonl): `tailscale status --json` summaries, no addresses.
- [worker-m4-pro-terminal.txt](worker-m4-pro-terminal.txt): Pro terminal with paths, prompt, IP and names anonymized.

Wiki report: [2026-11-28 three-Mac packed int8 federation](../../wiki/experiments/2026-11-28-three-mac-int8-federation.md).
