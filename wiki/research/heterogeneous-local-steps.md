---
title: "Heterogeneous local steps for the three-Mac run"
type: research
status: proposed
updated: 2026-11-30
sources: ["S06", "S163", "S184", "S187", "S188", "S189", "S190"]
---

# Heterogeneous local steps for the three-Mac run

**Status: proposed, not enabled.** The 4,096-line run used the same 32 local steps on every Mac. This page records whether unequal local steps (K_i) should follow, and how. It builds on the [heterogeneity guide](../guides/heterogeneity.md), the [2026-11-28 systems test](../experiments/2026-11-28-three-mac-int8-federation.md), and the [2026-11-29 uniform-K control](../experiments/2026-11-29-three-mac-4096-federation.md).

## Recommendation

Do it after the uniform-K control has finished and has validation perplexity. That control is now the [2026-11-29 K=32 / 25-round run](../experiments/2026-11-29-three-mac-4096-federation.md) (full val 25.83, test 25.10), not a 100-round K=8 recipe. Do not start at K = 14 for the M4s. Unequal K must come with speed-proportional shards and data-share weights, or it changes the training objective.

## The measured speed gap

**Measured (2026-11-28, eight steps per round):** M4 Pro 0.63–0.68 s per step, M4 Air 0.76–0.95 s, M1 2.9–4.6 s with gradient checkpointing. The M1 is 4–7× slower than the Pro and 3–6× slower than the Air, not 1/0.6 ≈ 1.7×. **Inferred:** without checkpointing the M1 should be about 25–30% faster, still 3–5× slower than the Pro.

**Measured 2026-11-29 (K=32, no M1 checkpointing):** Pro 0.64 s/step, Air typical 0.80 s, M1 typical 2.37 s (3.7× Pro median, up to 7.1×). Straggler gap 27.6 min of 48:59. Barrier residual after M1 compute still ~18.6 s/round.

**Inferred from that:** K = 14 on the M4s would still leave them idle for most of the M1's compute. Every K choice leaves the ~16–24 s of non-compute per round in place; only fewer rounds amortize it.

## What the literature says

- **Objective inconsistency.** Source-reported ([FedNova](../sources/S06.md), [publisher paper](../sources/S163.md)): with unequal K and plain weighted averaging, FedAvg optimizes a surrogate that weights client i by p_i K_i, not p_i. The error vanishes when client objectives are identical. **Inferred:** our shards are disjoint random draws from the same 4,096 lines, so the bias is small. The larger risk is that fast clients' shards gain weight.
- **IID robustness.** Source-reported ([FedProx](../sources/S187.md)): on synthetic IID data FedAvg is "rather robust" to unequal local work; the proximal term matters for non-IID data and can slow IID convergence.
- **Client drift.** Source-reported ([SCAFFOLD](../sources/S188.md)): drift grows with local steps. SCAFFOLD assumes a common K and doubles traffic, so it is not a fit here. **Inferred:** with 266–273 packed rows per client, a client doing 30+ AdamW steps per round moves toward its own shard. That argues for a cap on K.
- **Speed-proportional steps in language models.** Source-reported ([async Local-SGD](../sources/S189.md)): K_w = ⌊H · v(w) / max v⌋ from measured speed, with persistent AdamW and a warmup-cosine schedule per shard. It matched synchronous DiLoCo perplexity. [HALoS](../sources/S190.md) reports that adding dynamic local steps to synchronous DiLoCo cut the tokens needed by 10.8%. Both are full-parameter pretraining, not LoRA.
- **Adaptive optimizers.** Source-reported: FedNova's analysis covers SGD-family solvers and leaves adaptive optimizers to future work. **Inferred:** rescaling each delta by 1/K_i is still a reasonable heuristic for AdamW, because each step moves about one learning rate per coordinate. It is unproven.
- **Unknown:** no paper read here tests unequal K with factor-averaged LoRA and persistent AdamW. A missing source is not evidence of novelty.

## Protocol if enabled

1. **Stage 0, measured 2026-11-29:** uniform K = 32, warmup + cosine, 25 rounds, held-out evaluation. This is the control. Do not overwrite that folder with unequal-K.
2. **Stage 1:** K = 24/16/8 for Pro/Air/M1. Shards split 50/33/17% of rows so that every example is still seen three times. Aggregation weights equal each shard's token share. Plain FedAvg is applied; the FedNova aggregate is also computed server-side and logged (norm ratio and cosine to the applied update). About 50 rounds.
3. **Stage 2, only if stage 1 passes:** K from measured speed with a cap of 32, and FedNova as the applied rule in its own arm.

**Keep fixed:** the M1 at K = 8 as the anchor; AdamW moments persistent; schedule position set by round fraction, so every client is at the same point of warmup and decay. In the current uniform setup, the local step index is already equivalent to that.

**Log per client per round:** K_i, rows and tokens, compute, wait, delta norms for the A and B factors, delta norm divided by K_i, cosine between client deltas, error-feedback residual norm, and exposure counts (exactly three at the end).

**Falsification:** reject the heterogeneous arm if, at equal token exposure, final validation perplexity is worse than the uniform control by more than 1% or twice the seed spread, whichever is larger, or if it shows loss spikes the control does not. Accept only if it is within that margin and wall clock falls by at least 1.4×. Arithmetic predicts 1.6–2× (100 rounds down to about 50).

**Caveat:** if FedNova rescaling is applied after decoding, the slow client's int8 error is multiplied by about 2–3×, and client-side error feedback does not see that.
