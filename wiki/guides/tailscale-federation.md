---
title: "Run three-Mac federation over Tailscale with Flower"
type: implementation
status: active
updated: 2026-12-05
sources: ["S166", "S175", "S181", "S182", "S183"]
---

# Run three-Mac federation over Tailscale with Flower

The M4 Air 24 GB runs a CPU NumPy coordinator **and a separate local training process**. The M4 Pro 16 GB and M1 Air run one training process each. No AWS instance or fourth machine is used. Tailscale provides the encrypted network; Flower 1.43.0 provides gRPC dispatch/array transport. MacReduce supplies the trainer, signed logical identities, fixed-cohort reduction and persistent recovery state. Config `coordinator: m4-air` records this host; it is a machine label, not a Tailscale hostname.

**Scope:** this is an explicit fixed-round remote path, not the finalized proposal experiment. The [hardware batch/accumulation, data allocation, and synchronization calibration is still a TODO](../project/roadmap.md). `configs/federation.yaml` runs 32 packed local steps per round, 25 rounds on 4,096 lines or 80 on 12,288 (about three epochs each) with int8 deltas, error feedback, the reference warmup + cosine schedule, bfloat16 compute on the M4s, and float16 compute on the M1 (LoRA and AdamW float32 everywhere). The [2026-11-28 three-round test](../experiments/2026-11-28-three-mac-int8-federation.md) passed on all three Macs. The [2026-11-29 4,096-line run](../experiments/2026-11-29-three-mac-4096-federation.md) completed 25 rounds with full-split evaluation (test ppl 25.10). GPU `--data-size 12288` (uniform or `--heterogeneous`) has not been run. Five-client split `--data-size 12288 --heterogeneous` completed 80 rounds (test **26.54**; [report](../experiments/2026-12-05-five-client-split-12288.md)).

## Backend and cohort support

- `--mode gpu`: three logical clients, one GPU per Mac. Each client must pass a real forward/backward preflight.
- `--mode gpu_ane`: three combined clients: blocks 0–26 on the GPU, block 27 on the Neural Engine. All share the same adapter schema; a compile or execution failure aborts that client, without falling back to GPU.
- `--mode ane`: three clients with every decoder block on the Neural Engine, one forward and one backward program per block. Embedding, head, loss and AdamW stay on the GPU. Engine clients compute in float16.
- `--mode split`: one `gpu` and/or `ane` process per Mac (`machines.<id>.split.devices`). Default is **five** identities: GPU+ANE on each M4, GPU-only on the M1. On 2026-12-01 a six-worker run stalled at 5/6 because **M1 ANE never initialized** under system pressure on 8 GB ([report](../experiments/2026-12-01-six-client-split-stall.md)); that is why the M1 ANE replica was dropped. Restore six with `devices: [gpu, ane]` on the M1. On the M4 MacBook Pro 16 GB, a concurrent split preflight raised system-wide used memory by about 7.1 GiB ([record](../../evidence/ane-only-training-phase4-2026-11-30/README.md)). Five-client FedAvg is **measured** (test **26.04**; [report](../experiments/2026-12-01-five-client-split-4096.md)).

List identities and settings without loading models:

```sh
uv run macreduce federation plan --mode gpu
uv run macreduce federation plan --mode gpu_ane
uv run macreduce federation plan --mode ane
uv run macreduce federation plan --mode split
```

Per-machine `microbatch`, `accumulation`, `grad_checkpoint` and objective `weight` are explicit in [configs/federation.yaml](../../configs/federation.yaml). A machine can have nested `gpu`, `gpu_ane`, or `ane` overrides. Do not infer statistical weights from GPU speed. The example's uniform settings are a transport smoke control; calibration is deferred. Each process owns one resident model, local optimizer and deterministic sampler. Split mode runs two independent processes per Mac.

## What each teammate must do

1. Install/connect Tailscale on each Mac. Invite all three teammates into one authorized tailnet (each can use their own account), approve devices as required, and keep Tailscale connected. The local Mac was already Running/online when inspected; no peers were listed. No account or tailnet permissions were changed by this work.
2. Check the M4 Air's actual Tailscale IPv4/MagicDNS name. Logical IDs such as `m4-air-gpu` are config labels, not automatically network hostnames. Allow the Pro and the M1 to reach **TCP 8765 on the M4 Air** in your tailnet policy and macOS firewall. No public router forwarding, exit node, cloud relay you manage, Tailscale Funnel, or SSH server is required.
3. Use the same code/config and lockfile on all three machines. If changing config/mode, use a new run directory everywhere. The plan includes a code implementation hash, pinned model/data revisions and complete client settings; mismatches are rejected.
4. Share one random `MACREDUCE_TOKEN` securely between the three machines. Copy [`.env.example`](../../.env.example) to `.env` in the project root and fill in the token. Do not put it in YAML, Git, manifests, command-line arguments or chat. Do not send it to an assistant. `macreduce` loads `.env` automatically; a shell-exported token still wins.
5. Keep each machine plugged in and awake during its run. In split mode, memory budgets for two trainers would share the same physical RAM; no claim of an 8 GB M1 fit is made.

The official CLI documents `tailscale ip`, `status`, `ping` and `netcheck`; capture direct versus relayed paths when making later performance claims. [S166](../sources/S166.md), [S181](../sources/S181.md)

```sh
# On the M4 Air: find its overlay IP. On the Pro and M1: test that IP/name.
tailscale ip -4
tailscale status
tailscale ping AIR_TAILSCALE_IP_OR_NAME
tailscale netcheck
```

## Install and prepare on all three Macs

From the same MacReduce checkout:

```sh
uv sync --extra cpu --extra mlx --extra serve --extra ane --extra dev --extra federation --extra tracking
brew install mactop            # power, energy, thermals, GPU activity; without it those series are absent
uv run macreduce federation prepare --data-size both
```

The M4 Air also installs the MLflow server: add `--extra tracking-server` to its `uv sync`.

Preparation uses the existing pinned WikiText preparation code. Each machine caches the same corpus/model locally; the network carries adapter deltas rather than repeatedly shuffling training text or base weights. The actual normalized training-prefix hash must match the coordinator. First use of a backend may download the pinned model and compile kernels; allow for that before starting a timed experiment.

Set the shared token in `.env` on each Mac. For example, generate a token on the M4 Air with Python's `secrets.token_urlsafe(32)`, share it outside Git, and put the same `MACREDUCE_TOKEN=` line in every checkout's `.env`. The commands below load that file; they never print the token.

## Preflight hardware before joining

Run the command matching each machine's logical ID:

```sh
# Pro
uv run macreduce federation check --mode gpu --client m4-pro-gpu --execute
# M4 Air
uv run macreduce federation check --mode gpu --client m4-air-gpu --execute
# M1 Air
uv run macreduce federation check --mode gpu --client m1-air-gpu --execute
```

For combined mode, replace `--mode gpu` with `--mode gpu_ane` and the final `-gpu` client suffix with `-gpu_ane`. A passed combined check requires ANE forward and backward counters to advance under the existing device-mask gate. Run this independently on every actual Mac/OS. A local M4 test does not validate M1 compatibility. This checks finite execution, not a full numerical-quality or power-attribution study.

## Start the MLflow server (M4 Air, before the coordinator)

All three Macs send metrics to one MLflow server on the M4 Air, bound to its Tailscale address only. Metadata is SQLite and artifacts are files under `runs/mlflow/` (git-ignored). It has no login; the tailnet is the access boundary, as for the Flower port.

```sh
# M4 Air, third terminal; leave it running across runs
uv run macreduce federation tracking-server --host tailscale --port 5050
```

Open the same URL as `MACREDUCE_TRACKING_URI` in a browser on any tailnet Mac. Set `MACREDUCE_TRACKING_URI` and `MACREDUCE_FEDERATION_SERVER` in `.env` on all three Macs (see `.env.example`); worker and coordinator commands pick them up automatically, and `--tracking-uri` / `--server` override when needed. Without tracking URI, nothing is sent to MLflow; workers still write `system.jsonl`, `steps.jsonl`, and `system-summary.json`. With it, an unreachable server at start is an error; later send failures are printed and counted, and the local JSONL stays complete.

Port 5050, not MLflow's usual 5000: on macOS, port 5000 belongs to the AirPlay Receiver (Control Center), which answers `403 Forbidden` with `Server: AirTunes` (measured 2026-11-29). Each worker starts one mactop. Close any interactive `mactop` window on that Mac during a run; concurrent mactop instances on one Mac produced no samples (measured), and `system-summary.json` then reports `no samples`.

## Choose the data size

`--data-size` picks a preset from `configs/federation.yaml`; all participants must pass the same value.

| Value | Lines | Rows per Mac | Rounds × local steps | Single-Mac baseline |
|---|---|---|---|---|
| `4096` (default) | first 4,096, split three ways | 266–273 | 25 × 32 = 800 | packed local test **24.37**; federated test **25.10**; historical unpacked GPU 23.30 |
| `12288` | first 12,288, about 4,096 different lines per Mac | 833–863 | 80 × 32 = 2,560 | not yet |
| `both` | `4096`, then `12288` | | | |

Each size writes to its own subdirectory, `<output>/data-4096/` or `<output>/data-12288/`, with its own run ID and MLflow runs. With `both`, the coordinator starts the second size as soon as the first one's rounds finish; the first size's full validation and test keep running in their own process, and the coordinator waits for every evaluation before it exits. Workers reload the model for the second size and wait up to 15 minutes for its coordinator.

## Start a GPU run

Start **all three workers first**, wait until each prints `ready placement=` and `waiting for coordinator`, then start the coordinator. Workers load and compile the model without the coordinator; the coordinator's round-1 `join_s` is then only the time until those already-ready processes connect. Starting the coordinator first is what produced the 291 s round-1 "hello" on 2026-11-29 (that timer included join wait). Workers retry the Flower address for 15 minutes by default (`--reconnect-seconds`).

The Air's training client is a separate terminal/process from the coordinator. The coordinator bootstraps a common adapter on GPU once, then releases the base model; reduction itself is NumPy on CPU.

Workers only need `--client` and `--output` when `.env` points at the Air:

```sh
# M4 Air, worker terminal (.env: MACREDUCE_TOKEN, MACREDUCE_TRACKING_URI, MACREDUCE_FEDERATION_SERVER)
uv run macreduce federation worker --mode gpu --data-size 4096 \
  --client m4-air-gpu --output runs/federation-gpu/m4-air-gpu

# M4 Pro
uv run macreduce federation worker --mode gpu --data-size 4096 \
  --client m4-pro-gpu --output runs/federation-gpu/m4-pro-gpu

# M1 Air
uv run macreduce federation worker --mode gpu --data-size 4096 \
  --client m1-air-gpu --output runs/federation-gpu/m1-air-gpu
```

After all three are waiting, start the coordinator:

```sh
# M4 Air, coordinator terminal
uv run macreduce federation coordinator --mode gpu --host tailscale --data-size 4096 \
  --output runs/federation-gpu/coordinator
```

Wait for **Flower coordinator listening**.

## Start the 12,288-line heterogeneous GPU run (K + shards)

**Implemented, not measured.** `--heterogeneous` is GPU-only FedNova: quiet K **96 / 80 / 32**, Air **K=32** on eval-overlap rounds, shards ∝ K, pᵢ = line share. Same int8 wire, mactop `system.jsonl` / `steps.jsonl`, figures, MLflow, subset eval every 10 rounds. New directories. All three processes must pass the flag (it is in the plan hash).

```sh
uv run macreduce federation plan --mode gpu --data-size 12288 --heterogeneous

# Workers first (each Mac)
uv run macreduce federation worker --mode gpu --data-size 12288 --heterogeneous \
  --client m4-air-gpu --output runs/federation-gpu-12288-k-shards/m4-air-gpu
# Pro: --client m4-pro-gpu --output runs/federation-gpu-12288-k-shards/m4-pro-gpu
# M1:  --client m1-air-gpu --output runs/federation-gpu-12288-k-shards/m1-air-gpu

uv run macreduce federation coordinator --mode gpu --host tailscale \
  --data-size 12288 --heterogeneous \
  --output runs/federation-gpu-12288-k-shards/coordinator
```

`rounds.jsonl` adds per-client `local_steps` / `weight` and `aggregate` (FedNova cosine and norm vs plain FedAvg). Workers log `round/local_steps`. Omit `--heterogeneous` for the uniform K=32 4096 control.

## Start the 12,288-line heterogeneous five-client split run

**Measured 2026-12-05** (test **26.54**, val **27.20**, wall **3:08:31**). `--mode split --heterogeneous` is **not** the three-GPU K map. Extra K only on **M4 GPUs** (Pro **96**, Air **80** quiet / **32** eval-overlap). ANE clients and M1 stay **K=32**. Shards and pᵢ ∝ quiet K (96:32:80:32:32). FedNova. Same JSONL / mactop / figures / MLflow / GPU eval. All five workers plus the coordinator must pass `--heterogeneous`. Tree `runs/federation-split-5-12288-k-shards/`. Do not restore M1 ANE. Extra K on the Air GPU (eval host) became the late-run straggler; keep that client at **K=32** on a rerun.

```sh
uv run macreduce federation plan --mode split --data-size 12288 --heterogeneous

uv run macreduce federation worker --mode split --data-size 12288 --heterogeneous \
  --client m4-air-gpu --output runs/federation-split-5-12288-k-shards/m4-air-gpu
# also: m4-air-ane, m4-pro-gpu, m4-pro-ane, m1-air-gpu (five workers)

uv run macreduce federation coordinator --mode split --host tailscale \
  --data-size 12288 --heterogeneous \
  --output runs/federation-split-5-12288-k-shards/coordinator
```

## Start a GPU+ANE run (one process per Mac)

Same K=32 / 4,096-line recipe. Each Mac is one `gpu_ane` client: blocks 0–26 on the GPU (4-bit QLoRA), block 27 on the Neural Engine, fp16 engine programs, chip-native baked-weight compression ([decision 0006](../decisions/0006-three-mac-gpu-ane-and-split.md)). New output directory. Preflight every Mac first (`--mode gpu_ane --execute`). `uv sync` must include `--extra ane`.

```sh
# Preflight (each Mac, matching client id)
uv run macreduce federation check --mode gpu_ane --client m4-air-gpu_ane --execute
# then m4-pro-gpu_ane, m1-air-gpu_ane

# Workers first
uv run macreduce federation worker --mode gpu_ane --data-size 4096 \
  --client m4-air-gpu_ane --output runs/federation-gpu-ane/m4-air-gpu_ane
# Pro: --client m4-pro-gpu_ane --output runs/federation-gpu-ane/m4-pro-gpu_ane
# M1:  --client m1-air-gpu_ane --output runs/federation-gpu-ane/m1-air-gpu_ane

uv run macreduce federation coordinator --mode gpu_ane --host tailscale --data-size 4096 \
  --output runs/federation-gpu-ane/coordinator
```

Install `mactop` on **every** Mac (`brew install mactop`). Sampling starts even if `MACREDUCE_TRACKING_URI` is unset; without mactop the power series are absent, not zero. Keep MLflow on the Air for the live view. Each worker writes `system.jsonl` and PNG figures (`energy.png`, `memory.png`, `latency.png`, `utilization.png`) under `<output>/data-4096/figures/` when it exits. Redraw with `uv run macreduce federation figures <that directory>`.

## Start an ANE-only run (three workers: all 28 decoder blocks on the engine)

Three-Mac `--mode ane` is **measured** (GPU-eval test **27.40**; packed local ANE **26.89**). One process per Mac: `m4-air-ane`, `m4-pro-ane`, `m1-air-ane`. M1 ANE-only **initialized**, but its train loss stayed ~10; do not treat it as an equal quality client. Embedding, head, loss, and AdamW still use GPU/MLX. Coordinator eval stays GPU. **One mactop per Mac.** Tree `runs/federation-ane/`. [Report](../experiments/2026-12-03-three-mac-ane-4096.md).

```sh
uv run macreduce federation plan --mode ane --data-size 4096
# Expect three ids: m4-pro-ane, m4-air-ane, m1-air-ane

# Preflight on each Mac (compile 28 blocks; several minutes)
uv run macreduce federation check --mode ane --client m4-air-ane --execute
uv run macreduce federation check --mode ane --client m4-pro-ane --execute
uv run macreduce federation check --mode ane --client m1-air-ane --execute
```

Workers first. Wait until **all three** print `ready placement=` and `waiting for coordinator`. Close any interactive `mactop` window.

```sh
# M4 Air
uv run macreduce federation worker --mode ane --data-size 4096 \
  --client m4-air-ane --output runs/federation-ane/m4-air-ane

# M4 Pro
uv run macreduce federation worker --mode ane --data-size 4096 \
  --client m4-pro-ane --output runs/federation-ane/m4-pro-ane

# M1 Air — ANE only, no GPU worker
uv run macreduce federation worker --mode ane --data-size 4096 \
  --client m1-air-ane --output runs/federation-ane/m1-air-ane
```

```sh
uv run macreduce federation coordinator --mode ane --host tailscale --data-size 4096 \
  --output runs/federation-ane/coordinator
```

Wait for **Flower coordinator listening**. If M1 ANE compile fails, stop; do not fall back to GPU. **Measured 2026-12-03:** 25/25, 3/0, GPU-eval test **27.40**, val **28.37**. M4 retries ~390; M1 train loss ~10. Do not average a new M1 ANE adapter into FedAvg until a packed local M1 ANE run learns.

## Start a split run (five workers: GPU+ANE on the M4s, GPU only on the M1)

**Do not resume** a six-client directory. New plan hash, **1/5** weights, **five-way** shards. Stop the stalled M1 ANE worker; start a new tree `runs/federation-split-5/`. Every Mac must run this config (`machines.m1-air.split.devices: [gpu]`).

M4s: two processes each. M1: **one** GPU worker (`grad_checkpoint`). FixedCohort waits for all five. M4 ANE can still set the round time. **One mactop per Mac.** Same `.env` / MLflow. `uv sync --extra ane` on the M4s.

```sh
uv run macreduce federation plan --mode split --data-size 4096
# Expect five ids: m4-pro-gpu, m4-pro-ane, m4-air-gpu, m4-air-ane, m1-air-gpu

# M4 Air
uv run macreduce federation check --mode split --client m4-air-gpu --execute
uv run macreduce federation check --mode split --client m4-air-ane --execute
# M4 Pro
uv run macreduce federation check --mode split --client m4-pro-gpu --execute
uv run macreduce federation check --mode split --client m4-pro-ane --execute
# M1: GPU only
uv run macreduce federation check --mode split --client m1-air-gpu --execute
```

Workers first. Wait until **all five** print `ready placement=` and `waiting for coordinator`.

```sh
# M4 Air
uv run macreduce federation worker --mode split --data-size 4096 \
  --client m4-air-gpu --output runs/federation-split-5/m4-air-gpu
uv run macreduce federation worker --mode split --data-size 4096 \
  --client m4-air-ane --output runs/federation-split-5/m4-air-ane

# M4 Pro
uv run macreduce federation worker --mode split --data-size 4096 \
  --client m4-pro-gpu --output runs/federation-split-5/m4-pro-gpu
uv run macreduce federation worker --mode split --data-size 4096 \
  --client m4-pro-ane --output runs/federation-split-5/m4-pro-ane

# M1 Air — GPU only; do not start m1-air-ane
uv run macreduce federation worker --mode split --data-size 4096 \
  --client m1-air-gpu --output runs/federation-split-5/m1-air-gpu
```

```sh
uv run macreduce federation coordinator --mode split --host tailscale --data-size 4096 \
  --output runs/federation-split-5/coordinator
```

Wait for **Flower coordinator listening**. Eval on GPU. MLflow: **Model training**. Resume the five `--output` paths with `--mode split`. Six-client split is `split.devices: [gpu, ane]` on the M1 and a different output root. **Measured 2026-12-01:** 25/25, 5/0, GPU-eval test **26.04**, val **26.74** ([report](../experiments/2026-12-01-five-client-split-4096.md)).

## Packed single-Mac control (no FedAvg)

Same `configs/federation.yaml` recipe, one process, persistent AdamW, no Flower, no int8 wire, no averaging. `--mode` selects placement (`gpu`, `gpu_ane`, `ane`). Local `--mode split` is **two independent processes**, not a merged job: GPU client and ANE client, each with its own `--output`. They do not FedAvg. One process that uses GPU+ANE together is `--mode gpu_ane`. Default `--client` is the coordinator Mac's only identity in that mode (`m4-air-gpu`, `m4-air-gpu_ane`, or `m4-air-ane`); split requires `--client`. `--control` picks the comparison:

| `--control` | Data | Rounds × 32 on `--data-size 4096` | Separates |
|---|---|---|---|
| `equal-steps` (default) | union of the prefix | 25 × 32 = **800** | packing / K / schedule vs FedAvg, **not** tokens |
| `equal-tokens` | union | 75 × 32 = **2,400** on a 3-client mode; **150 × 32** on `split` | FedAvg vs the same token count as that cohort |
| `one-shard` | that `--client`'s federated IID shard | 25 × 32 = **800** | FedAvg vs more passes on **less** data |

Use a **new** `--output` per control. Resume with `--resume` on the same directory; a different `--control` is a different plan hash. Optional `--tracking-uri` logs a `centralized` MLflow run. **Measured 2026-11-30** on the Air: `equal-steps` test **24.37**; `equal-tokens` test **25.80** (overfit after 800 steps); Air `one-shard` test **27.55** ([800-step](../experiments/2026-11-30-packed-local-4096.md), [token controls](../experiments/2026-11-30-packed-local-token-controls.md)).

```sh
uv run macreduce federation prepare
# Already measured
uv run macreduce federation local --mode gpu --data-size 4096 \
  --client m4-air-gpu --output runs/packed-local-4096
# Token-matched (about 3× the 941 s GPU time, plus subset evals through version 75)
uv run macreduce federation local --mode gpu --data-size 4096 \
  --control equal-tokens --client m4-air-gpu --output runs/packed-local-4096-tokens
# One federated shard (Air's third of the 4,096 lines)
uv run macreduce federation local --mode gpu --data-size 4096 \
  --control one-shard --client m4-air-gpu --output runs/packed-local-4096-air-shard
```

On the Pro, pass `--client m4-pro-gpu` (and that Pro shard for `one-shard`). Combined and engine controls (new `--output`; unmeasured vs the GPU 24.37):

```sh
uv run macreduce federation local --mode gpu_ane --data-size 4096 \
  --output runs/packed-local-4096-gpu-ane
uv run macreduce federation local --mode ane --data-size 4096 \
  --output runs/packed-local-4096-ane
# Two terminals: independent GPU replica and ANE replica (no sync; one-shard is 1/6 of the prefix)
uv run macreduce federation local --mode split --data-size 4096 \
  --client m4-air-gpu --output runs/packed-local-4096-split-gpu
uv run macreduce federation local --mode split --data-size 4096 \
  --client m4-air-ane --output runs/packed-local-4096-split-ane
```

`gpu_ane` / `ane` need `uv sync --extra ane`. Packed local scores validation/test on that client's placement (the Flower coordinator still evaluates on GPU). Two split processes on one Mac share mactop (one samples, the other records `shared`) and do **not** share weights. MLflow: **Model training** sidebar, not GenAI; eval curves are logged by the parent from `evaluations.jsonl`.

A lightweight network check after the coordinator is listening (`--server` with no host uses `MACREDUCE_FEDERATION_SERVER`):

```sh
uv run macreduce federation check --mode gpu --server
```

This check establishes TCP reachability only; signed plan/data/backend admission happens when the worker joins. Clients train concurrently through Flower. A commit requires exactly all expected authenticated logical IDs. Missing, duplicate, stale, malformed or failed results do not produce a smaller-cohort average. The example uses explicit objective weights and does not claim that factor averaging equals dense-update averaging or centralized AdamW.

Leave the old `macreduce federate --execute` command to its existing one-Mac experimental behavior; the new `macreduce federation ...` commands are the remote path.

Optional: an SSH local forward to an M4 Air coordinator bound to `127.0.0.1` can carry the same gRPC port. In that case workers use `127.0.0.1:LOCAL_PORT`. Plain gRPC binds/resolves only to loopback or Tailscale IPv4, not public/wildcard interfaces. Tailnet transport encrypts traffic and application HMAC authenticates envelopes/checksums; this compatibility protocol is not claiming mutual TLS.

## Recovery and outputs

The coordinator writes `state.json` and immutable per-version `adapter-*.npz` files, publishing the state pointer last. Its final adapter is the global model adapter. Each client writes `worker.json` plus an initial checkpoint and round generations containing its adapter, AdamW moments, update counter, sampler cursor and exact prepared outgoing delta. Client files are local training/recovery state, not a substitute for the coordinator's final aggregate.

A lost response or coordinator restart reuses the same cached delta for the same run/version/start hash. A failed local training/preparation attempt restores the previous local trainer state. A client missing optimizer history for an advanced global version is rejected rather than silently reset. This is process-restart recovery, not a claim of power-loss durability or exactly-once physical network delivery.

After a coordinator failure, preserve **every** participant's directories. Restart the workers with their original outputs (they wait up to 15 minutes), then the coordinator with `--resume`. Do not run two processes against the same worker directory. When the reconnect budget is exhausted, fix connectivity and rerun the same command. An interrupted attempt may need explicit restarts of all participants; no automatic leader election or quorum reduction is implemented.

```sh
uv run macreduce federation coordinator --mode gpu --host tailscale --data-size 4096 \
  --output runs/federation-gpu/coordinator --resume
```

With `--data-size both --resume`, a size whose rounds are all committed only reruns its missing evaluations, and a worker skips a size whose final round it already prepared. If the coordinator still needs that final round, rerun that worker with the single size, for example `--data-size 4096`. MLflow runs are found again by run ID, role and client, so a resumed run continues its curves.

## Metrics and where they live

Local files are the record; MLflow is the shared live view of the same numbers.

| Where | Cadence | Metrics |
|---|---|---|
| Worker run, `train/*` | every local step (sent once per round) | loss, learning rate, pre-clip gradient norm, step seconds, tokens/s |
| Worker run, `round/*` | every round | loss, tokens, compute, encode, checkpoint write, idle time waiting for the next round, tokens/s, peak MLX memory, update bytes, local delta norm, error-feedback residual norm, energy and joules per token over the round |
| Worker run, `net/*` | every round | Tailscale MB received and sent since the last round (summed over peers), peers on a direct versus relayed path |
| Worker run, `sys/*` | every 2 s (sent every 10 s) | total/GPU/CPU/ANE/DRAM power, cumulative energy, GPU active % and frequency, CPU %, SoC and GPU temperature, thermal level, DRAM bandwidth, memory and swap used, network in/out Mb/s, Wi-Fi rate, battery % and AC power. Also in the worker's `system.jsonl` |
| Coordinator run, `round/*`, `client/*`, `progress/*` | every round | wait for the slowest client, join wait, hello RPC, commit, commit-to-commit wall time, token-weighted loss, straggler gap, total payload, global update norm, per-client compute/loss/idle/peak MLX bytes/process RSS at the barrier, cumulative tokens, ETA |
| Coordinator run, `eval/*` | baseline, every `eval_every_rounds`, final | validation-subset loss and perplexity; final full validation and test loss and perplexity |

Power, energy and temperature come from `mactop` and are system-wide; on the M4 Air they include the coordinator, the evaluator and the MLflow server. Without `mactop` those series are absent, not zero. At the end each run uploads its JSONL files as MLflow artifacts.

The coordinator writes `rounds.jsonl` (per-client compute, encode, bytes, **that client's** `peak_memory_bytes` and `process_maxrss_bytes`, dtype, Tailscale path) and `tailscale.jsonl`. Peak MLX bytes come from the worker process that trained, signed inside the update envelope and also sent as a Flower scalar so a copied coordinator number cannot replace them. `join_s` is time waiting for the cohort to connect; `hello_s` is only the ready RPC and FitIns pack. A separate evaluator process on the coordinator writes `evaluations.jsonl`: a fixed seeded subset of validation batches every the preset's `eval_every_rounds`, then full validation and test after the last round (about 20 minutes on the M4 Air; the coordinator waits for it, workers may exit). Evaluation uses the single-Mac convention (mlx-lm `evaluate`, batch 8, WikiText lines), so the final test perplexity is comparable to the single-Mac curve. A crashed evaluator stops the coordinator with committed state intact; it is never skipped. gRPC/WireGuard overhead and retransmissions are unknown, not zero. All files under `runs/` are git-ignored.

## Why Flower, and what remains project-owned

The independent library review found official Flower MLX examples and a working resident-client compatibility route. We reuse Flower's transport and parallel RPC scheduling rather than another custom HTTP service. Modern ClientApp lifecycle does not preserve a resident MLX model across messages, and context state is not durable restart storage. The pinned compatibility API preserves the supplied client instance. MacReduce owns authentication, exact cohort policy, array validation and atomic model/optimizer recovery. [S182](../sources/S182.md), [S183](../sources/S183.md)

This route uses two pinned compatibility internals (client session and gRPC lifecycle). Upstream's public wrapper is deprecated and starts telemetry threads even with sending disabled; its macOS platform subprocesses caused an observed threaded-gRPC startup failure during validation. The adapter bypasses that wrapper rather than monkey-patching upstream code. Version checks and integration tests guard the boundary. Migration to a supported resident-worker deployment architecture remains a maintenance TODO; do not upgrade Flower independently on one Mac.

See the [2026-11-28 packed int8 run](../../evidence/tailscale-federation-2026-11-28-int8/README.md), the [2026-11-24 physical GPU pilot](../../evidence/tailscale-federation-2026-11-24/README.md), the [2026-11-12 one-Mac loopback/preflight record](../../evidence/tailscale-federation-2026-11-12/README.md), [current state](../project/state.md), [transport guide](transport.md) and [deferred study design](../research/three-mac-wireless-federation.md).
