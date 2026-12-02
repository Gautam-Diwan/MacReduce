---
title: "Six-client split stall: M1 ANE never initialized, 2026-12-01"
type: experiment
status: measured
updated: 2026-12-02
sources: []
---

# Six-client split stall: M1 ANE never initialized, 2026-12-01

## Question and preregistered hypothesis

Does `--mode split` with **six** Flower identities (GPU + 28-block ANE on every Mac, including the M1 Air 8 GB) complete the same 25×32 packed int8 recipe as [GPU FedAvg](2026-11-29-three-mac-4096-federation.md) (test 25.10)? Falsify if a client never joins, or if the coordinator averages a smaller cohort.

## Reproduction

America/New_York 2026-12-01 ~22:02–23:13. Run `0db0ca5e-20fb-43d0-9bd5-f042a13903ea`, plan hash `9f057f3b…`, `implementation_sha256` `7093002d…`, `data_hash` `fc4f0c8e…` (same prefix as GPU FedAvg). Output tree `runs/federation-split/` (git-ignored). Pointer: [evidence/federation-split-2026-12-01](../../evidence/federation-split-2026-12-01/README.md). Six expected ids including `m1-air-ane`.

Inspected on the Air checkout: coordinator `state.json` / `evaluations.jsonl` / `tailscale.jsonl`; Air GPU/ANE `tailscale.jsonl` only; Pro GPU/ANE `terminal.txt` + `tailscale.jsonl`; M1 GPU `terminal.txt` (also contains the ANE compile attempt). **No** `m1-air-ane/` directory, **no** `rounds.jsonl`, **no** `worker.json` / `steps.jsonl` / `system.jsonl`.

## Raw artifacts and validity checks

Coordinator `version` **0**; `receipts` empty. GPU val-40 at v0: loss 4.123, **ppl 61.74**, 46 s, `device=gpu` (matches GPU/`gpu_ane` v0). Flower never committed round 1. Tailscale at coordinator listen (`2026-12-02T03:52:35Z`): Air↔Pro **direct**; M1 (`MacBook Air (199)`) **idle**. Air workers first `connect` ~22:02 ET; coordinator listen ~22:52 ET.

## Results

**Measured:** zero of 25 rounds. FixedCohort waited **5/6**. M4 Pro GPU warmup ~1.4 step/s (`bfloat16`). M4 Pro ANE **did** compile 28 blocks (`ane_compress=int8`, 5 backward retries on 2 warmup steps, ~1.2 step/s) and reached `ready`. M1 GPU warmup **4.11 s/step**, `ready` GPU `float16`, then UNAVAILABLE retries. M1 ANE: log line `compiling neural engine stack: 28 blocks 0-27, sequences 512`, ANEForge pre-A16 Q.4 crop-DMA warning, then **KeyboardInterrupt**. Never printed `ready placement=`. Pro workers then `GOAWAY` / `TimeoutError` at 23:13:41 after the coordinator was torn down.

**Team-reported / inferred (not mactop):** the M1 Neural Engine stack **never initialized** because of **system pressure** on the 8 GB machine (GPU replica already resident while 28 packed-512 ANE programs compiled). There is no `system.jsonl` on that process because it never became a worker. A 16 GB concurrent split preflight had already used about +7.1 GiB.

**Unknown:** split FedAvg perplexity vs 25.10 / 28.17. No trained aggregate.

## Interpretation and next step

**Supported:** six-client split **does not complete** when M1 ANE cannot join. The coordinator **does not** average 5/6.

**Design decision:** drop `m1-air-ane` (`machines.m1-air.split.devices: [gpu]`). That **five-client** cohort is the default after this stall ([0006](../decisions/0006-three-mac-gpu-ane-and-split.md), commit `f6dba50`). Do not `--resume` `runs/federation-split/`.

**Next:** five-worker run in `runs/federation-split-5/`. Do not retry 28-block ANE on the M1 as a second replica.
