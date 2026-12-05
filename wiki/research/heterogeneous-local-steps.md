---
title: "Heterogeneous local steps for the three-Mac run"
type: research
status: proposed
updated: 2026-12-05
sources: ["S06", "S163", "S184", "S187", "S188", "S189", "S190"]
---

# Heterogeneous local steps for the three-Mac run

**Status: implemented, unmeasured on three GPU Macs.** Split-5 12288 `--heterogeneous` is measured (test 26.54; [report](../experiments/2026-12-05-five-client-split-12288.md)) — that is not this GPU arm. Uniform **K = 32** on every Mac is the measured control ([2026-11-29 GPU FedAvg](../experiments/2026-11-29-three-mac-4096-federation.md): full val **25.83**, test **25.10**). Enable with `--mode gpu --data-size 12288 --heterogeneous`. Do not pass `--heterogeneous` with ane/split. Loopback/CPU tests cover FedNova and shards; quality is unknown until a Flower run.

**Update 2026-12-03:** do **not** cut M1 below K = 32. Extra rounds re-send the **5.83 MB** int8 payload and pay the ~16–24 s non-compute tax more often; that is worse than leaving the M1 at 32. **Priority arm:** `--data-size 12288`, **both** higher M4 K **and** shards ∝ K, FedNova `Δᵢ/Kᵢ`, **pᵢ = token share**. GPU only. Not ANE (M1 ANE train loss ~10 on [2026-12-03](../experiments/2026-12-03-three-mac-ane-4096.md)).

## Recommendation

**Priority (quality + idle):** GPU `--mode gpu`, **`--data-size 12288 --heterogeneous`**, 80 rounds, **K = 96 / 80 / 32** (Pro / Air / M1) on quiet rounds, **K_Air = 32** when subset eval overlaps the Air worker (rounds **1, 11, 21, …** because version 0 is scored at listen). **Shards ∝ K:** **46.2% / 38.5% / 15.4%** of the 12,288 lines (96:80:32). **pᵢ** = that line share (same as quiet K). **Applied** aggregate: FedNova `τ_eff ∑ pᵢ (Δᵢ / Kᵢ)` with `τ_eff = ∑ pᵢ Kᵢ` after int8 decode. LR is frozen for the round at the **base-K (32)** cosine tick, not each client's AdamW index. New tree e.g. `runs/federation-gpu-12288-k-shards/`; do not overwrite the 4096 K=32 control. Commands: [Tailscale runbook](../guides/tailscale-federation.md).

**Not first:** extra K on **equal** 4096 thirds (repeats union-2400 overfit). Equal-K 12288 (idle remains). K=8 on M1 (more syncs).

Default K still fills the M1 barrier without adding rounds. 12288 already has **80** payloads; that is the cost of more unique text, not a reason to shrink M1 K.

## The measured speed gap

**Measured (2026-11-28, eight steps per round):** M4 Pro 0.63–0.68 s per step, M4 Air 0.76–0.95 s, M1 2.9–4.6 s with gradient checkpointing.

**Measured 2026-11-29 (K=32, no M1 checkpointing):** Pro 0.64 s/step, Air typical 0.80 s, M1 typical 2.37 s (3.7× Pro). Wall **48:59**; Pro idle **27.6 min**. Barrier residual after M1 compute ~18.6 s/round. Int8 **5.83 MB** every round.

**Inferred:** K ≈ 14 on the M4s still leaves them idle. Cutting M1 K and adding rounds (old Stage 1, K = 24/16/8, ~50 rounds) **increases** syncs. That plan is **superseded**.

## Eval-overlap rounds (factor this into K_Air)

Coordinator GPU eval is a **40-batch subset** every `eval_every_rounds` (**5** on 4096, **10** on 12288), then full val+test after the last round. It runs on the **M4 Air** next to `m4-air-gpu`. **Measured** on GPU FedAvg and split-5 (4096): Air compute **61–64 s** on rounds **6, 11, 16, 21** vs quiet **~23–32 s**. **Inferred for 12288:** the same hitch on rounds **11, 21, 31, …** (after each subset). Pro does **not** hitch the same way. M1 stays ~70–90 s and still sets most barriers.

**Inferred:** those Air spikes are eval overlap, not a slower ANE/GPU. Headroom on an eval round is **M1 compute − Air(K=32+eval) ≈ 10–20 s**, not the quiet ~50–70 s.

| Round type | Pro K (fill idle) | Air K | M1 K |
|---|---:|---:|---:|
| Quiet | **96** (~61 s at 0.64 s/step) | **80** (~64 s at 0.80 s/step) | **32** (~76 s) |
| Eval-overlap (4096: 6, 11, 16, 21; 12288: 11, 21, 31, …) | **96** (eval is not on the Pro) | **32** (already ~60 s; do not add steps) | **32** |

Do **not** pick a single K_Air from the quiet mean and use it on eval rounds: Air would **become** the straggler (~60 s + 48 extra steps × 0.80 s ≈ 100 s) and the barrier would move from M1 to Air.

**Alternatives for the hitch (not required for Stage 1):** eval in a process that does not share the Air GPU with the worker; eval on CPU; skip subset eval and only score at the end (loses the v5/v10 curve). Any of those would let K_Air stay 80 every round. Until then, **round-conditional K_Air**.

Log `K_i` every round so the coordinator’s FedNova 1/Kᵢ uses the K that was actually run.

## What the literature says

- **Objective inconsistency.** Source-reported ([FedNova](../sources/S06.md), [publisher paper](../sources/S163.md)): unequal K and plain averaging optimizes a surrogate weighted by **pᵢ Kᵢ**. **Inferred:** 1/Kᵢ on each decoded delta, then pᵢ, is the Stage 1 rule. AdamW is **not** in FedNova’s theorems; treat 1/Kᵢ as a heuristic arm.
- **IID robustness.** Source-reported ([FedProx](../sources/S187.md)): FedAvg is “rather robust” to unequal local work on synthetic IID; the proximal term is for non-IID. Our shards are disjoint IID draws of WikiText. FedProx is **not** the first arm.
- **Client drift.** Source-reported ([SCAFFOLD](../sources/S188.md)): drift grows with local steps; SCAFFOLD assumes common K and **doubles** traffic. **Inferred:** cap M4 K (~96–128), do not fill until the last millisecond.
- **Speed-proportional K.** Source-reported ([async Local-SGD](../sources/S189.md), [HALoS](../sources/S190.md)): K from measured speed in full-parameter pretraining, not LoRA. Useful analogy, not a copy-paste.
- **Unknown:** unequal K + factor-averaged LoRA + persistent AdamW + int8 error feedback is untested here.

## Extra K vs larger unique shards (why both, on 12288)

| | Extra K, equal 1/3 shards | Larger shards, equal K=32 | **Both (priority)** |
|---|---|---|---|
| Preset | 4096 or 12288 | 12288 | **`--data-size 12288`**, 80 rounds |
| K | 96/80/32 | 32/32/32 | **96/80/32** (Air **32** on eval-overlap) |
| Line share | 33/33/33 | ∝ speed, K unused | **46.2 / 38.5 / 15.4** (96:80:32) |
| Idle | Down | Unchanged | **Down** |
| Unique text on M4 | Same as equal split | Up | **Up** (~5.7k / 4.7k lines vs 4.1k equal third) |
| Unique text on M1 | Same | Down | Down (~1.9k lines) |
| Inferred shard-epochs on **12288** | M1 ~3, M4 at K=96 **~9** on ~850 rows | All **~3** | **~6.5 on every Mac** (shares ∝ K ⇒ same epochs; packing ~848 rows / 4096-line third from the 12288 equal split; more unique rows than 4096’s ~9 epochs of ~270) |
| 3-epoch budget at this K | Need ~2.2× packed rows vs 12288 | Already ~3 | Hold ~3 epochs only with **~27k** lines; 12288 is a **deliberate** ~7-epoch pass on larger shards |
| FedNova | Required | Optional (K equal) | **Required**; pᵢ = token share |
| First? | Systems-only on 4096 | Idle remains | **Yes — quality + idle on 12288** |

**Inferred:** equal-shard extra K on 4096 is the packed union-2400 failure. Equal-K 12288 grows text but leaves M4s idle. **Both on 12288** gives M4s extra unique lines **and** work during the M1 barrier. Everyone still does **~6.5** shard-epochs, not 3 — that is more local fitting than Stage 0, on **3×** the prefix. Falsify if full val is clearly worse than a **uniform-K 12288** control (unrun; must run or accept no same-preset baseline). Do not compare 12288-both only to 4096 test **25.10**.

## Protocol if enabled (revised)

1. **Stage 0, measured 2026-11-29:** uniform K = 32, **4096**, 25 rounds, GPU. Control for the small preset only. Do not overwrite.
2. **Priority (implemented, unmeasured):** GPU `--mode gpu --data-size 12288 --heterogeneous`, 80 rounds. **K_Pro = 96**, **K_Air = 80** quiet / **32** on eval-overlap (**1, 11, 21, …**), **K_M1 = 32**. **Shards 46.2 / 38.5 / 15.4%** of 12,288 lines. **pᵢ** = line share. **Applied** FedNova `τ_eff ∑ pᵢ (Δᵢ / Kᵢ)`. Log cosine and norm vs plain FedAvg. LR by **round fraction** of base K=32. Persistent AdamW. Int8 rescale **after** decode. New tree e.g. `runs/federation-gpu-12288-k-shards/`. Optional same-preset control: 12288, K=32, **equal** thirds.
3. **Optional systems check:** 4096, extra K, **equal** shards — expect little quality win.
4. Later: eval off the Air GPU so K_Air can stay 80; or a ~27k-line prefix if we insist on ~3 epochs at this K.

**Falsification (priority arm):** vs **uniform-K 12288** (if run): full val worse by >1% or 2× seed spread, or Air eval rounds make Air the straggler, or M1 train loss diverges. Wall clock should stay ~M1-bound (~80 × ~100 s ≈ **2.2 h** rounds plus evals), **not** 1.4× faster than 4096 — more data, same barrier. The old 1.6–2×-from-fewer-rounds claim is **withdrawn**.

**Caveat:** after 1/Kᵢ, M1’s int8 error in the mean is ~K_M4/K_M1 ≈ 3× the Pro’s. Client error feedback does not see the server rescale.

## Other alternatives (why / why not)

| Idea | Why consider | Why not first |
|---|---|---|
| Old Stage 1: K_M1 = 8, ~50 rounds | Shrink M1 work | **Rejected:** more 5.83 MB syncs and 16–24 s taxes; network/barrier dominate M1 |
| Drop the M1 | Simplest quality; two-M4 FedAvg | Abandons the three-Mac story; M1 GPU **does** learn (unlike M1 ANE) |
| Async / stale M1 (Local-SGD, every-2-round M1) | Hide M1 latency | Not FixedCohort; different algorithm; stale AdamW; extra implementation |
| SCAFFOLD / FedProx | Drift / non-IID theory | SCAFFOLD doubles traffic; FedProx for non-IID; shards are IID WikiText |
| Equal K, early-stop ~round 15 | Subset val **best at v15 (23.93)** then 24.25; stop before plateau | Does not use idle GPUs; does not add unique data; still 15 syncs of the small corpus |
| Equal K, `--data-size 12288` (80×32) | 3× unique lines per Mac, still ~3 shard-epochs | **Idle remains**; **80** payloads; right **data** move, not a substitute for K |
| Smaller/no subset eval | Removes Air 61–64 s hitch | Loses the v5/v10/v15 curve used to see the plateau |
| Eval on CPU or another Mac | Lets K_Air stay 80 | Extra engineering; do after Stage 1 if Air eval rounds bound the run |
| Further wire compression / skip rounds | Fewer bits | Unimplemented; would help 12288’s 80 rounds more than K |
| Fill M4 idle with **more K on 4,096 lines** only | Uses wait time | **Conflicts with the plateau:** extra passes on 266–273 rows is the [equal-tokens](../experiments/2026-11-30-packed-local-token-controls.md) failure mode (2,400 union steps test **25.80** vs 800 **24.37**) |

## More data vs idle vs the ~round-15 plateau

**Measured:** GPU FedAvg subset val is best at **version 15 (23.93)**, then **24.24 / 24.25**. Packed **union 800** test **24.37**; **union 2,400** (same tokens as 3×800 FedAvg) test **25.80** — extra steps on the **same 4,096 lines overfit**. FedAvg 25.10 is better than one shard (27.55) and worse than 800 union steps.

So: **do not** spend M4 idle on more epochs of the 4,096-line thirds. That is how you lose the 24.37→25.80 packed result inside FedAvg.

**Priority scaling path:** **both** extra K **and** shards ∝ K on **12288** (table above). 80 × 5.83 MB is acceptable for that preset. Do not start this on ANE or mix M1 ANE into the average.

**First run:** the 12288 both-arm, not extra-K-only on 4096. If wall-clock allows, also run uniform-K 12288 as the same-preset quality control.

Five-client split is a **different** schedule ([note](heterogeneous-split-five.md)): `--mode split --heterogeneous` uses GPU-extra K only (ANE 32), not 96/80/32 on every identity.
