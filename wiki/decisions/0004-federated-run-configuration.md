---
title: "Decision 0004 Federated run configuration: 32 local steps, data presets, MLflow"
type: decision
status: active
updated: 2026-12-05
sources: ["S06", "S184", "S189"]
---

# Decision 0004 Federated run configuration: 32 local steps, data presets, MLflow

**Decision (2026-11-29, by the project lead):** the three-Mac federated QLoRA run uses 32 local steps per round. The data size is chosen per run on the command line (4,096 lines, 12,288 lines, or both in sequence). All three Macs report metrics to one MLflow server on the M4 Air. Each choice below records the previous value so a run that goes wrong can be traced to, and rolled back from, one change.

**Quality result:** 4,096-line three-Mac FedAvg full val 25.83 / test **25.10** ([2026-11-29](../experiments/2026-11-29-three-mac-4096-federation.md)). Packed union 800: test **24.37**. Packed union 2,400: test **25.80**. Air shard 800: test **27.55** ([token controls](../experiments/2026-11-30-packed-local-token-controls.md)). Gap vs 800-step union is **+0.73** test ppl, not a missing-token effect. The 23.30 number is still not this recipe. GPU `12288` (uniform or `--heterogeneous`) is unrun. Split-5 `12288 --heterogeneous` is measured: test **26.54**, val **27.20** ([2026-12-05](../experiments/2026-12-05-five-client-split-12288.md)).

## Choices and how to back them out

| Choice | Now | Before | Reason | To back out |
|---|---|---|---|---|
| Local steps per round | 32 | 8 (commit `2186353`), 2 (2026-11-24 pilot) | Rounds cost 16–24 s outside compute ([2026-11-28 test](../experiments/2026-11-28-three-mac-int8-federation.md)); 32 steps cuts the 4,096-line run from 100 rounds to 25 | `training.local_steps: 8` and preset `rounds: 100`, `eval_every_rounds: 10` |
| Data size | `--data-size 4096`, `12288` or `both` | fixed 4,096 lines | Lets the lead decide between the run with a baseline and the run with more data per Mac ([discussion](../log.md)) | pass `--data-size 4096` |
| 4,096-line preset | 25 rounds, eval every 5 rounds | 100 rounds, eval every 10 | 25 × 32 = 800 steps per Mac, about three epochs of 266–273 packed rows per Mac | as above |
| 12,288-line preset | 80 rounds, eval every 10 rounds | did not exist | 80 × 32 = 2,560 steps per Mac, about three epochs of 833–863 rows per Mac | do not pass `12288` |
| Learning-rate schedule | 300-step warmup, cosine to 1e-6 over rounds × 32 steps | same since `2186353`; constant before | Same shape as the single-Mac reference | `recipe.lr_schedule: null` |
| M1 gradient checkpointing | off | on | Peak memory without it was 2.3 GB on the M4s; the M1 has 8 GB | `grad_checkpoint: true` under `m1-air` |
| Metrics | MLflow server on the M4 Air plus local JSONL | local JSONL only | One live view of loss, perplexity, power, energy, bandwidth across three Macs | omit `--tracking-uri` |

## Consequences and risks

- **Inferred:** with 32 local steps, each client moves further from the global adapter between averages. With AdamW and IID shards this is expected to be stable, since DiLoCo [S184](../sources/S184.md) uses hundreds of inner steps. It is still a change from the measured 8-step test. Watch `round/delta_norm`, `round/global_update_norm`, `train/grad_norm` and the validation subset in the first five rounds.
- **Measured:** M1 compute median 75.9 s/round without checkpointing; 4,096-line wall 48:59 (then ~21 min of queued full eval). Split-5 12288 `--heterogeneous` wall **3:08:31** plus ~23 min finish eval (Air GPU, not only M1, set late barriers).
- The 12,288-line run has no single-Mac baseline, so its perplexity must not be reported as a federation-versus-single-Mac comparison until one exists. It is also not the 4,096-line run with more data only: steps per Mac and evaluation cadence differ.
- With `both`, the first size's full validation and test run on the Air's GPU while the second size trains. Air step times in that window are slower; the M1 still sets the round time.
- MLflow has no login and is reachable only on the tailnet. Local JSONL files remain the record; MLflow failures are printed and counted, never hidden.
- Uniform K=32 without `--heterogeneous` remains the default (this decision). Split-5 12288 `--heterogeneous` is **measured** (test 26.54; extra K on the eval-host Air GPU became the straggler). GPU 12288 `--heterogeneous` (K 96/80/32) is still unmeasured ([gpu](../research/heterogeneous-local-steps.md), [split](../research/heterogeneous-split-five.md)).

## Where it lives

`configs/federation.yaml` (presets, 32 steps), `src/macreduce/federation/plan.py` (`data_sizes`, presets), `cli.py` (`--data-size`, `--tracking-uri`, `tracking-server`, `federation local --control`), `local.py` (`equal-steps` / `equal-tokens` / `one-shard`), `tracking.py` (MLflow and `mactop` sampling), the [Tailscale runbook](../guides/tailscale-federation.md) (commands and the metric table).
