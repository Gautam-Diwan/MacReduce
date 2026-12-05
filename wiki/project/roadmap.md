---
title: "Implementation order and completion gates"
type: plan
status: active
updated: 2026-12-05
sources: ["S27", "S32", "S33"]
---

# Implementation order and completion gates

## Pinned TODO — return after remote connectivity is established

- [ ] **Calibrate the heterogeneous study:** measure each Mac's warmed microbatch/accumulation throughput and memory; choose objective-preserving data allocation/weights, data-progress schedule, common-K or justified unequal-work policy, and a sync sweep. The [revised research](../research/three-mac-wireless-federation.md) is proposed; no 1/2/4 ratio or K is finalized. The user explicitly deferred this work.
- [x] **Validate the three physical Macs (GPU pilot):** 2026-11-24 Flower/Tailscale GPU cohort completed three rounds with 0 failures ([report](../experiments/2026-11-24-three-mac-gpu-federation.md)). 2026-11-28: packed int8 systems test ([report](../experiments/2026-11-28-three-mac-int8-federation.md)). 2026-11-29: 4,096-line 25×32 packed run with held-out eval ([report](../experiments/2026-11-29-three-mac-4096-federation.md)). Remaining: GPU `--data-size 12288` (uniform or `--heterogeneous`). Split-5 12288 `--heterogeneous` measured 2026-12-05 (test 26.54). Six-client split stalled 2026-12-01. Five-client split 25×32 measured (test 26.04). `gpu_ane` 25×32 measured 2026-11-30 (test 28.17). No separate coordinator host.
- [x] **Training optimizations before the three-epoch run:** packed 512-token steps, compiled GPU step (M4s), int8 wire with error feedback, K = 32, and checkpoint pruning ran on the three Macs for 25 rounds. Token-matched packed controls measured 2026-11-30 (union 2,400 test 25.80; Air shard test 27.55). Remaining from the [strategy](../research/training-optimization-strategy.md): outer momentum, FFA-LoRA, time-budgeted rounds. Offline codec/step measurements: [2026-11-27](../../evidence/training-optimization-2026-11-27/README.md).
- [x] **Run three-Mac GPU+ANE:** 2026-11-30 25×32 `gpu_ane` committed; GPU-eval test **28.17** ([report](../experiments/2026-11-30-three-mac-gpu-ane-4096.md)). Remaining: one-block / 28-block peak-256 ladder. Five-client split measured (test 26.04). M1 two-replica 28-block ANE did not initialize (system pressure).
- [ ] **Complete the scientific experiment runner:** 4,096-line GPU FedAvg (test 25.10), gpu_ane FedAvg (28.17), equal-step packed union (24.37), token-matched union (25.80), Air one-shard (27.55), and packed ANE local GPU-eval (26.89) are measured. Remaining: all-reduce cell, GPU `--data-size 12288` (uniform or `--heterogeneous`), K sweep at the 800-step packed budget. Split five-client 4096 test 26.04 and 12288 heterogeneous test 26.54 are measured.
- [ ] **Maintain the Flower boundary:** migrate the pinned compatibility client/server lifecycle to a supported architecture that preserves resident trainers and durable state; keep auth/cohort/replay tests when upgrading.

## Earlier dated roadmap

This plan follows [decision 0003](../decisions/0003-build-target.md). The 10-805 calendar supplied on 2026-10-27 is feedback 2026-10-28, teams 2026-11-02, check-in 2026-11-18, report 2026-12-01. Effort figures are estimates, not measurements.

The course project is heterogeneous federated learning on WikiText-2, still named MacReduce. The curve is three epochs of the first 4,096 training lines. `macreduce federate` lists GPU, combined GPU and Neural Engine, and split clients, repeated on every Mac. FedAvg is the communication reduction and a per-step all-reduce is the control. The payload is the adapter delta. Multi-Mac cells wait for a second machine. The serving table below is future scope, not the submitted dataset, metric, and baseline. As of the 2026-10-25 study, items 1, 2, 4, and the local half of item 6 have measured results on one M4 for the Qwen2.5 pair ([evidence](../../evidence/serve-benchmark/README.md)). The serving pin is now Qwen3, with a token check and no new speed sweep ([Qwen3 check](../../evidence/serve-equivalence-qwen3/README.md)). The 2026-10-26 amendment allows a private-API ANE stack when it addresses an open gap, and adds a QLoRA baseline on WikiText-2. Item 5's CPU draft ran once. Its ANE gate times a decoder block and a 28-layer Qwen3-0.6B-shaped forward ([decoder](../../evidence/ane-decoder/README.md), [infer](../../evidence/infer-qwen3/README.md)). The saved decoder ranking omitted the Neural Engine because only two bandwidth samples cleared 1 GB/s. The full-depth package did not fit on the remaining disk. The pinned Qwen3 weights are still not converted. The earlier convolution record remains ([usage](../../evidence/ane-usage/README.md)). Item 7 was not run. The joint time-to-first-token and decode hypothesis was not met. An early end-of-sequence stop was not observed: all 45 Qwen2.5 sweep trials hit the 32-token cap.

| Order | Work package | Window | Exit evidence |
|---|---|---|---|
| 1 | **Pin and verify the engine.** Pin `mlx`, `mlx-lm`, one target model and one or two draft models; verify greedy equivalence of speculative versus plain decoding on the M4 before any timing ([S33](../sources/S33.md) failures) | by 2026-10-31 | Pinned versions in a manifest; equivalence report with token-level diff; any failing model pair excluded with the reason |
| 2 | **Harness and trace.** Request trace with short chat, long-context, and code segments; A-B-B-A runner in fresh processes with a noise floor ([S27](../sources/S27.md) method); TTFT, decode tok/s, requests per minute, bytes, exact-match | by 2026-11-05 | One static sweep on the M4: k in {0,1,2,4,8} with the GPU drafter; raw JSON plus a summary; noise floor stated |
| 3 | **Proposal** | 2026-11-06 | Proposal cites the sweep; states hypothesis, baselines, falsification, and what needs a second Mac |
| 4 | **D2 adaptive depth.** Per-step k from running acceptance and measured draft and verify costs; compare with best fixed k | by 2026-11-13 | A-B-B-A result per trace segment; ablation with D1 and D3 fixed |
| 5 | **D1 drafter engine.** CPU-stream drafter concurrent with GPU verify; ANE gate: Core ML conversion of the draft model, placement check by power or compute plan, parity gate; include the ANE engine only if the gate passes | by 2026-11-20 | Engine cost table; gate outcome recorded either way; if the gate fails, that is the finding for direction 2 |
| 6 | **D3 prefix source, local.** `mlx_lm.cache_prompt` files on disk; decide reuse versus recompute from prefix length, bytes, and measured disk rate | by 2026-11-25 | Crossover curve on the M4 with both static arms shown |
| 7 | **D3 remote arm (only with a second Mac).** Pull KV from peer versus send prompt for remote prefill versus local; reuse the existing chunked artifact transfer; measure the link rather than assuming it | 2026-11-20 to 2026-11-30 | Same crossover with link rate as a parameter; if no second Mac, report the arm as not run |
| 8 | **Combined policy and report.** All three decisions against the hindsight-best static triple; negative results kept | by 2026-12-03 | Final tables, limitations, and an updated [state](state.md) and [log](../log.md) |

## What is reused from the existing code

The coordinator and worker processes, chunked artifact transfer with hashes, and the run-manifest conventions in `macreduce` are reusable for telemetry collection and KV-file movement. The trainer itself is not on the critical path and stays as the measured prototype described in [state](state.md).

## Definition of finished

Pinned versions; greedy equivalence verified; A-B-B-A results with a noise floor for each decision alone and combined; the hindsight-best static baseline reported honestly; the ANE gate outcome recorded; the second-Mac arm either measured or marked not run; limitations and the unverified items from [gaps](../research/gaps.md) in the report. Do not describe this as satisfying a general-purpose MapReduce assignment; map and reduce describe the scheduler's structure only.
