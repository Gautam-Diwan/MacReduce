---
title: "Heterogeneous local steps for five-client split"
type: research
status: measured
updated: 2026-12-05
sources: ["S06", "S163", "S187", "S188", "S189", "S190"]
---

# Heterogeneous local steps for five-client split

**Status: implemented; 12288 five-client run measured 2026-12-05.** Enable with `--mode split --data-size 12288 --heterogeneous`. Extra K only on M4 GPUs (**96 / 80**), ANE and M1 **32**, Air GPU **32** on eval-overlap. FedNova, shards ∝ quiet K. Do not copy the three-GPU K **96/80/32** vector onto five identities. Commands: [Tailscale runbook](../guides/tailscale-federation.md). Report: [2026-12-05](../experiments/2026-12-05-five-client-split-12288.md).

**Do not** cut M1 below K=32 (same 5.83 MB / ~16–24 s tax). **Do not** restore M1 ANE (six-client stall; [2026-12-03 ANE](../experiments/2026-12-03-three-mac-ane-4096.md) M1 train loss ~10). GPU only for the quality 12288 arm is still the better first run ([three-Mac note](heterogeneous-local-steps.md)).

## How split-5 actually did (measured)

Same 25×32 packed int8 recipe as GPU FedAvg. Five identities, **1/5** weights, **five-way** shards. Wall **45:45** then ~17 min full GPU eval. Test **26.04**, full val **26.74**.

| | split-5 | 3-GPU FedAvg | packed GPU local | packed ANE local | gpu_ane | 3-Mac ane |
|---|---:|---:|---:|---:|---:|---:|
| Full test | **26.04** | **25.10** | **24.37** | **26.89** | 28.17 | 27.40 |
| Full val | 26.74 | 25.83 | 25.20 | 27.89 | 28.91 | 28.37 |
| Subset best | v15 **24.66** then 24.87 / 25.04 | v15 **23.93** then 24.24 / 24.25 | — | — | v15 26.41 | — |

**Inferred quality:** +0.94 test ppl vs three GPU clients is **not** a missing-token effect in the 3-GPU sense. Two stacked causes: **(1)** 40% of FedAvg is 28-block ANE (local ANE test 26.89); **(2)** five-way shards are **smaller** than three-way, so K=32 already does **~4.9 shard-epochs** of ~160 packed rows, not ~3 of ~270. Union-2400 overfit (test **25.80**) is the same failure mode with even smaller shards.

**Measured systems:** barrier mean **99 s**. M1 GPU (checkpointing on) mean **80.5 s** still sets the barrier. Quiet M4s finish in **27–40 s**. Air GPU **61–64 s** on eval-overlap rounds **6, 11, 16, 21** (coordinator GPU eval on the Air). Pro GPU idle vs M1: **~22 min** over 25 rounds (`25 × (80.5 − 27.2)`). ANE peak **0.82 GB**; sticky-peak was **not** on this run (retries ~6300; later ane-only ~390).

Same-Mac **GPU + ANE** share one SoC. Extra K on **both** identities is not two independent idle fills.

## How split-5 12288 heterogeneous did (measured 2026-12-05)

80 rounds, FedNova, shards ∝ K. Full test **26.54**, full val **27.20** (worse than 4096 split **26.04**). Subset **23.29 at v10**, then rose to ~26. Wall **3:08:31**. Pro GPU K=96 mean **70.6 s**. Air GPU extra K became the straggler **43/80** rounds. Air ANE retries **1365**, peak **0.82 GB**. Quality bet and 2.2 h wall bet **falsified**. Extra K only on **Pro GPU**; keep Air GPU at **32** if it hosts eval+ANE.

## Epoch math (inferred)

Packed density ~848 rows / 4096-line third (12288 equal 3-way). Five-way line share is 1/5.

| Preset | Rows / client (equal shards) | Steps | Shard-epochs |
|---|---:|---:|---:|
| 4096, K=32, 25 rounds (measured recipe) | ~164 | 800 | **~4.9** |
| 12288, K=32, 80 rounds | ~509 | 2,560 | **~5.0** |
| 3-GPU 12288, K=32, equal thirds | ~848 | 2,560 | **~3.0** |

**12288 does not restore a 3-epoch budget for five clients.** It triples unique lines per client but keeps ~5 passes because 80×32 is sized for **three** shards, not five. Holding ~3 epochs at uniform K=32 needs ~853 rows/client ≈ **~21k** prefix lines.

## Extra K vs shards vs both (five clients)

Idle-fill K from quiet step times (M1 80.5 s, **if** each client were alone on the Mac): Pro GPU ~**96**, Pro ANE ~**76**, Air GPU ~**80** quiet / **32** eval, Air ANE ~**64**, M1 **32**. **Do not ship that vector.** Concurrent GPU+ANE on one Mac would both try to occupy the same remaining 40–47 s and contend for the GPU head/AdamW (ANE still runs embedding/head/loss on GPU).

| | Extra K, equal 1/5 shards | Larger shards, equal K=32 | Both (shards ∝ K) |
|---|---|---|---|
| 4096 | ~15 epochs of ~160 rows | n/a (prefix fixed) | still tiny M1 shard |
| 12288 | M4s ~9–15 epochs of ~509 rows | all **~5** epochs of more lines; **idle remains** | if K∝speed and shards∝K: **same epochs for all**, **~11** if you fill idle on every identity; **~8.6** if only **one** extra-K client per M4 (GPU 96/80, ANE 32, M1 32) |
| Idle | Down | Unchanged | Down |
| ANE in the mean | Still 40% pᵢ if weights follow K | Still 40% if equal pᵢ | If shards∝K, ANE **pᵢ drops** (slower → smaller shard); that may **help** quality vs 1/5 ANE |
| FedNova | Required if K differs | Optional | Required |
| First for split-5? | **No** (overfit) | Data move, idle remains | Only with a **capped** K vector or a **~45k-line** prefix to hold ~3 epochs at idle-fill K |

**Inferred:** the three-GPU “both on 12288 → ~6.5 epochs” story is **worse** here (~9–11) unless K is capped or the prefix grows. Prefer **not** copying `--heterogeneous` onto split until a 3-GPU 12288 control exists.

## Recommendation (split-5 / 12288)

**Not first:** idle-fill every identity; extra K on 4096 five-way shards; M1 K&lt;32; six-client M1 ANE.

**If the goal is quality at 12288:** run the **three GPU** `--heterogeneous` arm, not split. Split-5 already lost 0.94 ppl to ANE + small shards.

**If the goal is a five-client 12288 systems+quality compromise:**

1. **Keep K_M1 = 32.** Eval-overlap: **K_Air-GPU = 32** (already ~62 s). Air ANE can stay 32 (eval is the GPU process).
2. **Machine-level extra K, not five independent fills.** One extra-K identity per M4 — the **GPU** (faster, better local quality): quiet **K_Pro-GPU ≈ 96**, **K_Air-GPU ≈ 80**, ANE clients **32**, M1 **32**. Sum K = 272. FedNova `τ_eff ∑ pᵢ Δᵢ/Kᵢ`.
3. **Shards ∝ that quiet K** (96:32:80:32:32 → pᵢ **35.3 / 11.8 / 29.4 / 11.8 / 11.8%**). ANE influence drops vs 20%. Inferred ~**8.6** shard-epochs on 12288 — still more fitting than 3-GPU 12288-both (~6.5). Cap GPU K at **48** if the subset curve rises (sum K 192, ~6.0 epochs, less idle fill).
4. **pᵢ = line share**, not live tokens, unless packing density differs a lot. Log both.
5. **LR by round fraction** of base K=32 (same as the three-GPU arm).
6. Sticky-peak ANE (now in code) should cut retries vs this run’s ~6300; that **shortens** ANE compute and **increases** ANE idle — do not spend that on extra ANE K on 12288.

**Measured vs that bet:** full test **26.54 vs 26.04** (falsified quality). Wall **3:08:31**, not 2.2 h (Air GPU extra K). Uniform-K 12288 five-client control still unrun.

## Alternatives (why / why not)

| Idea | Why consider | Why not first |
|---|---|---|
| Copy 3-GPU `--heterogeneous` onto 5 ids | Code exists | Wrong K map; GPU-only flag; ANE+GPU contention; ~11 epochs |
| Equal K, `--data-size 12288` | 3× unique lines per client | **~5 epochs** not 3; idle remains; ANE still 40% |
| Downweight ANE pᵢ, keep K=32 | Directly treats 26.89-quality clients | Does not cut idle; still 5-way small shards unless prefix grows |
| Drop ANE clients (3-GPU 12288) | Best quality path; idle fill already designed | Abandons the split story for that run |
| Early-stop ~v15 | Subset best **24.66** | Does not add unique data; still 15 syncs of ~160-row shards |
| Sticky peak only | Faster ANE, fewer retries | More idle unless K/shards change; quality of sticky 64 vs 256 unmeasured at FedAvg |
| SCAFFOLD / FedProx | Drift / non-IID theory | SCAFFOLD doubles 5×5.83 MB; shards are IID WikiText |
| Async / stale M1 | Hide M1 latency | Not FixedCohort |
| Grow prefix to ~21k, equal K=32 | True ~3 epochs five-way | Unrun tokenizer/eval; idle remains |
| Grow prefix to ~45k + idle-fill K + shards∝K | ~3 epochs at high K | Far outside current presets |

## First run if time-boxed

1. Three-GPU **`--data-size 12288 --heterogeneous`** (already implemented).
2. Optional split-5 **uniform K=32 12288** as the five-client data control (expect ~5 epochs, test likely still worse than 3-GPU).
3. Five-client **`--mode split --data-size 12288 --heterogeneous`** is **measured**: test **26.54**, val **27.20**, wall **3.1 h**, subset min v10 **23.29** then rose. Extra K on Air GPU failed (became straggler). Cap Air GPU at **32**; extra K only on Pro GPU. GPU `--heterogeneous` 12288 is still unmeasured.
