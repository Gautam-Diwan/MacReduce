---
title: "Three-Mac packed int8 GPU federation, 4,096 lines, 25 rounds"
type: experiment
status: measured
updated: 2026-11-30
sources: ["S20", "S166", "S181", "S182", "S183", "S184"]
---

# Three-Mac packed int8 GPU federation, 4,096 lines, 25 rounds

## Question and preregistered hypothesis

Does the [decision 0004](../decisions/0004-federated-run-configuration.md) recipe (32 packed local steps, 25 rounds on the first 4,096 WikiText-2 lines, int8 deltas, warmup+cosine, coordinator evaluation, MLflow) complete on the three physical Macs with every client in every round? After the [2026-11-28 three-round systems test](2026-11-28-three-mac-int8-federation.md), the remaining criteria were held-out perplexity, a full ~3-epoch token budget, and whether Tailscale stayed direct for ~50 minutes.

Fixed before the run: pass if 25/25 rounds commit with three results and zero failures, losses are finite, updates stay int8-sized (~5.83 MB), evaluation writes subset and full-split rows, and per-client compute / barrier / path are logged. Quality was compared after the fact to the collaborator-reported single-Mac GPU QLoRA test perplexity of 23.30 on WikiText-2 ([M4 16 GB report](../../evidence/M4_16GB/README.md)); that baseline is **not** a packed rerun of this commit at 800 steps. Unequal-K was **not** enabled; this run is the uniform-K control in [heterogeneous local steps](../research/heterogeneous-local-steps.md).

## Reproduction

Run `dbb69adb-f856-49ed-9141-ce113f680347`, plan hash `26c2fade…`, `implementation_sha256` `c7399197…`. America/New_York 2026-11-29 ~21:59–23:10 (rounds 48 min 59 s, then ~21 min of queued full eval). Coordinator and `m4-air-gpu` on the M4 Air 24 GB; `m4-pro-gpu` on the M4 Pro 16 GB; `m1-air-gpu` on the M1 Air 8 GB. Tailscale overlay, Flower 1.43. Commands, hashes and redacted JSONL: [evidence/federation-4096-2026-11-29](../../evidence/federation-4096-2026-11-29/README.md). Gitignored tensors: `runs/federation-4096-2026-11-29/`.

Pinned Qwen3-0.6B-4bit `73e3e38d…`, WikiText-2 `b08601e0…`, seed 1, rank 8 / scale 2, AdamW 1e-4 peak, weight decay 0.01, clip 1.0, 300-step warmup then cosine to 1e-6, uniform weights 1/3, packed 512-token rows, int8 g64 + error feedback. `grad_checkpoint: false` on all three clients. Compute dtype bfloat16 (M4s) / float16 (M1); LoRA and AdamW float32.

## Raw artifacts and validity checks

Coordinator `rounds.jsonl` (25 rows), `evaluations.jsonl` (8 rows), `state.json` version 25. Flower: 3 results, 0 failures every round. Tokens 16,384 per client per round. MLflow: coordinator 29/29 sends, Air worker 326/326, Pro worker closed with artifacts; **M1 never created an MLflow run** (still no tracking files or terminal log from that Mac). Air, Pro, and M1 `worker.json` share run ID, plan hash, data hash, and start hash; all three report `optimizer_updates` 800 and `cursor` 800. M1 `peak_memory_bytes` is **2,263,290,082**, identical to both M4s and identical to the coordinator receipt — this is the M1 process's `mx.get_peak_memory()`, not a copied M4 number. The 2026-11-28 M1 peak of 1.36 GB was **with** gradient checkpointing; this run had `grad_checkpoint: false`. M1 `compute_dtype` is `float16` (`gpu`). Disk on the M1 copy: `keep_generations=2` left `initial` + `round-000023` + `round-000024`; last `trainer.json` is cursor/updates 800. **Missing from the copy:** `system.jsonl` / `system-summary.json` (energy, SoC temp, GPU%, thermal_state), `residual.npz`, adapter tensors, terminal log. After this run, updates stamp `client` on the signed metrics, require that client's `peak_memory_bytes`, copy process RSS, and log `client/<id>/peak_memory_bytes` on the coordinator. That logging change is **not** measured on these 25 rounds.

Some test sequences longer than 512 tokens were truncated (logged lengths 533 and 563).

## Results

### Quality (measured)

Perplexity is `exp(token-weighted loss)` from `evaluations.jsonl`. Subset = 40 validation batches; full validation 307 batches; full test 361 batches.

| Version | Split | Loss | PPL | Seconds |
|---|---|---|---|---|
| 0 | val 40 batches | 4.123 | 61.74 | 50 |
| 5 | val 40 | 3.267 | 26.24 | 73 |
| 10 | val 40 | 3.206 | 24.68 | 69 |
| 15 | val 40 | 3.175 | **23.93** | 70 |
| 20 | val 40 | 3.188 | 24.24 | 69 |
| 25 | val 40 | 3.188 | 24.25 | 50 |
| 25 | **full val** | 3.252 | **25.83** | 592 |
| 25 | **full test** | 3.223 | **25.10** | 632 |

Local train loss at v25 ~2.82–2.85 (different shards; not held-out). Tokens: 25 × 32 × 512 × 3 = 1,228,800 supervised train tokens; 800 packed steps per client.

**Inferred:** training from ~62 subset ppl to 25.1 test ppl is a real WikiText-2 LM. Versus the [packed single-Mac control](2026-11-30-packed-local-4096.md) (test **24.37**), FedAvg is **+0.73** test ppl at equal steps and **fewer** tokens on the control. The 25.10 vs ~23.30 historical GPU number is **+1.8 ppl** and is mostly packing/budget, not federation. Subset ppl bottomed at v15 then rose; full val is 1.6 ppl worse than the v25 subset.

### Systems (measured)

| Client | Compute / round | s / step | vs Pro |
|---|---|---|---|
| M4 Pro | mean 20.4 s (19.6–21.3) | 0.64 | 1.0× |
| M4 Air | mean 29.6 s, **median 25.5 s** | 0.80 typical | 1.25× typical |
| M1 | mean 86.5 s, **median 75.9 s** (63–143) | 2.37 typical | **3.7× median, 4.2× mean, up to 7.1×** |

Per-step times match the 2026-11-28 K=8 test (Pro 0.63–0.68 s, Air 0.76–0.95 s, M1 2.9–4.6 s). Barrier mean **105 s**, median **97 s**. M1 compute is **81%** of barrier on average. Int8 payload **5,827,584 B** every round. Both training peers `path=direct` on all 25 coordinator snapshots. From the **M1** Tailscale log: the Air peer is `direct` at round-1 and round-3, `idle` on the other 24 events (including connect), and never `derp`. Byte counters to the Air still grow every round (~6.3 MB rx and ~6.4 MB tx per round after the first FitIns; ~152 / 156 MB cumulative). **Inferred:** `idle` is Magicsock with no live flow at snapshot time, not a relayed path. The Pro peer is `idle` in every M1 snapshot because FitRes goes to the coordinator on the Air.

Air/Pro mactop (system-wide, not per-process): Air 37.3 kJ over 2651 s (~14.1 W); Pro 36.4 kJ over 2655 s (~13.7 W). M1 energy, GPU%, SoC temp, and `thermal_state` are **unknown** (no `system.jsonl` in the copy; mactop/MLflow likely never started on that Mac). The 63–143 s M1 compute spread is **timed** on the coordinator; cause (throttle vs GC vs cold vs extra load) is not measured. Last-round M1 compute on disk is 69.8 s (fast cluster, not a 143 s round). Peak 2.26 GB on 8 GB unified memory **fits**; it does not by itself explain the 4–7× step-time gap. Checkpointing was off, so the 8 GB / checkpointing hypothesis for *this* run is **not** the memory-pressure story (that hypothesis applied to the 1.36 GB checkpointed 11-28 run).

### Wall clock of the 25 rounds (measured 48 min 59 s = 2939 s)

Timers are `hello_s` + `barrier_s` + `commit_s` (2934 s) plus ~5.5 s unaccounted (encode of the next global, Tailscale snapshot, logging). GPU-seconds overlap and must not be summed into wall.

| Slice | Seconds | % of 48:59 | Definition |
|---|---:|---:|---|
| Round-1 join hello | 291 | 9.9% | Then: `hello_s` included wait-for-cohort. **Fix (unmeasured here):** start workers first; `join_s` vs `hello_s` are now separate |
| Hellos rounds 2–25 | 7 | 0.2% | ~0.26 s/round ready RPC + pack |
| M1 `compute_s` (critical path) | 2163 | 73.6% | `load_adapter` + 32 steps + snapshot |
| Barrier after M1 compute | 469 | 16.0% | Mean 18.8 s/round; see tail |
| Commit (`commit_s`) | 3.3 | 0.1% | FedAvg + `state.json` / adapter write |
| Unaccounted vs 48:59 | 5.5 | 0.2% | Next-global encode, logging |

**GPU occupancy (overlaps):** Pro train 510 s, Air 740 s, M1 2163 s (3413 GPU-seconds). Pro barrier-idle 2121 s; Air 1891 s. Straggler gap `m1 compute − pro compute` = **1653 s (27.6 min)**: Pro finished SGD, M1 still stepping.

**Barrier tail (469 s):** M1 `encode_s` is only 4.8 s total (0.19 s/round). Air/Pro checkpoint is 0.05–0.07 s/round (MLflow). Remaining ~18.6 s/round is **not split**: Flower gather, sequential coordinator int8 decode of three updates (inside `aggregate_fit` before `barrier_s` is stopped), M1 post-step FitRes, gRPC, overlay transfer. **Inferred:** a 6 MB direct-path copy is not 18 s (that would be ~2–3 Mbps). Same 14–26 s residual as the three-round test.

**Eval vs wall:** 40-batch jobs after v5/10/15/20 overlapped rounds 6/11/16/21. Air `compute_s` doubled to 52–54 s those rounds (**+110 s** Air GPU vs its 25.4 s non-eval median). **Added barrier time: 0 s** (Air still finished before M1). After rounds, `finish()` blocked ~21.2 min (v25 subset 50 s + full val 592 s + test 632 s). v0 subset (50 s) sat inside the 291 s join.

## Interpretation and next step

The 0004 4,096-line recipe **completed** as a systems and quality run: 3/3 every round, direct Tailscale, int8 size held, evaluation present. Systems hypotheses from 2026-11-28 **held** at K=32. Quality: the model trained; vs packed local test 24.37 the FedAvg gap is **+0.73 ppl**, not the +1.8 vs 23.30.

Keep this folder as **Stage 0 uniform-K control**. Do not mix unequal-K here. Token-matched packed controls are measured: union 2,400 test **25.80**, Air shard test **27.55** ([report](2026-11-30-packed-local-token-controls.md)). FedAvg 25.10 is better than one shard and worse than 800 union steps (24.37). Next: K in {8,16,32} at the 800-step packed budget, then `--data-size 12288`. Unequal K remains proposed as **12288 + K 96/80/32 + shards ∝ K + FedNova** ([note](../research/heterogeneous-local-steps.md)); the old K=8-on-M1 plan is superseded. M1 peak memory is now measured from that worker. Still missing: M1 energy/thermals (`system.jsonl`), MLflow on the M1, and `residual.npz`. On the next federated run, set `MACREDUCE_TRACKING_URI` and install `mactop` on the M1, start workers until `ready`, then the coordinator.

This report does not supersede 2026-11-28 as the first int8 timing test. It supersedes it for **held-out perplexity**, **K=32 wall-clock accounting**, and **hour-scale Tailscale path**.
