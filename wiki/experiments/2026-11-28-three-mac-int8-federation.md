---
title: "Three-Mac packed int8 GPU federation systems test"
type: experiment
status: measured
updated: 2026-11-30
sources: ["S166", "S181", "S182", "S183", "S184", "S185"]
---

# Three-Mac packed int8 GPU federation systems test

## Question and preregistered hypothesis

Does the [optimized federated recipe](../research/training-optimization-strategy.md) (packed 512-token rows, compiled GPU step, eight local steps, per-Mac compute dtype, int8 deltas with error feedback) complete three rounds on the three physical Macs? Is each round's time accounted for well enough to decide on a longer run without another short test?

Fixed before the run: pass if all three rounds commit with every client, losses are finite, the update is int8-sized (about 6 MB, not 20 MB), the M1 fits in memory, and per-client compute, wait, bytes and Tailscale path are logged. Model quality was not a criterion; no evaluation existed yet.

## Reproduction

Run `9c70a741-8237-4a1b-96f7-bdc66ef4d817`, code `87237d3`, 2026-11-28 about 23:16–23:19 America/New_York. Coordinator and `m4-air-gpu` on the M4 Air 24 GB, `m4-pro-gpu` on the M4 Pro 16 GB, `m1-air-gpu` on the M1 Air 8 GB, Tailscale overlay. Pinned Qwen3-0.6B-4bit, rank 8 / scale 2, constant lr 1e-4, AdamW weight decay 0.01, clip 1.0, seed 1, uniform weights. Compute dtype bfloat16 on the M4s, float16 on the M1 with gradient checkpointing; LoRA and AdamW float32 everywhere. Commands, plan and hashes: [evidence/tailscale-federation-2026-11-28-int8](../../evidence/tailscale-federation-2026-11-28-int8/README.md); M1 worker record: [evidence/tailscale-federation-2026-11-28-m1-int8](../../evidence/tailscale-federation-2026-11-28-m1-int8/README.md).

## Raw artifacts and validity checks

Coordinator `rounds.jsonl` (per-round wait, hello, per-client compute, encode, bytes, memory, dtype, Tailscale path), `state.json` receipts, and all three `worker.json` files share run ID and plan hash. Three results and zero failures per committed round. Tensors stay in gitignored `runs/`. Hostnames, overlay IP and personal paths are removed from the retained copies.

Two earlier attempts that night failed in round 1 on the M1 (`nonfinite local update`; second attempt `step 2/8 loss=nan`). The coordinator refused a two-client average both times. Cause, reproduced on the Air with the M1 config: float16 LoRA weights and AdamW state. AdamW's eps of 1e-8 is zero in float16, so the second update divided zero by zero. The fix keeps trainables and optimizer state in float32 and casts only the frozen base. Preflight now runs two real updates, so this failure is caught by `check --execute`.

## Results

**Measured:**

- 3/3 rounds committed. Round commits 53 s and 40 s apart; waits for the slowest client 61.6 s, 52.0 s, 39.5 s. Round 1 also waited 15.6 s for joins.
- Compute per round (eight steps, 4,096 tokens): Pro 5.0–5.4 s, Air 6.1–7.6 s, M1 23.2–37.2 s. The M1 sets the pace; its compute is 58–64% of each wait.
- Not compute: 23.5 s, 18.2 s, 15.9 s per round (wait minus M1 compute and encode). Download, M1 checkpoint writes, upload and Flower overhead are in that figure and are not separated.
- Update size 5,827,584 bytes in int8, 3.47× smaller than the 2026-11-24 fp32 payload. Tailscale counters agree (about 6.4 MB each way per peer per round).
- Both peers on a direct Tailscale path at every round.
- Peak MLX memory: M4s 2.26 GB, M1 1.36 GB.
- Mean local training loss 3.66, 3.48, 3.36 (different batches; not a quality metric).

**Inferred, not measured:** a three-epoch run is about 805 packed steps per client, so about 101 rounds at K = 8, or roughly 70–90 minutes at these round times. The 2026-11-24 settings projected 31–50 hours. The non-compute time is probably not mostly network, given a direct path and 6 MB payloads.

**Unknown at the time of this test:** held-out perplexity; heat and path behaviour over an hour; why M1 compute fell across rounds; energy. Held-out quality and hour-scale path are now in the [2026-11-29 4,096-line run](2026-11-29-three-mac-4096-federation.md); this page stays the K=8 three-round systems record.

## Interpretation and next step

The systems criteria passed. Another three-round test of the same stack would add little. What a full run still lacks is held-out evaluation, a real learning-rate schedule and an M1 without checkpointing. Those were implemented next ([log](../log.md)). Heterogeneous local steps would remove most M4 idle time but change the objective; it is a separate, later arm ([research note](../research/heterogeneous-local-steps.md)).

This report supersedes the [2026-11-24 pilot](2026-11-24-three-mac-gpu-federation.md) for per-client timing, payload size and Tailscale path. It does not supersede it as the first physical run.
