---
title: "Decision 0006 Three-Mac GPU+ANE and split federation: placement, ANE encoding, observability"
type: decision
status: active
updated: 2026-12-03
sources: ["S57", "S76", "S94", "S58"]
---

# Decision 0006 Three-Mac GPU+ANE and split federation: placement, ANE encoding, observability

**Decision (2026-11-30):** the 4,096-line K=32 packed int8 recipe stays the federated training recipe. Two new cohort layouts reuse it: `--mode gpu_ane` (three combined clients) and `--mode split` (per-Mac gpu/ane clients). Default split is **five** clients (M1 GPU-only). The packed single-Mac control (`macreduce federation local`) uses the same modes: one `gpu_ane` or `ane` process, or two `split` processes on this Mac. Neural Engine **compute** is fp16 on every Mac. Frozen ANE weights use the encoding that chip can **stream**. System samples (energy, GPU/ANE power, GPU active %, memory, thermals, step latency) are written locally even when MLflow is unset. Packed local `--mode ane` on the M4 Air is **measured** (800 steps, GPU eval: test **26.89** vs GPU packed **24.37**; [report](../experiments/2026-11-30-packed-local-ane-4096.md)). Three-Mac `--mode gpu_ane` is **measured** (test **28.17** vs GPU FedAvg **25.10**; M4 one-block retries ~1500, M1 0; [report](../experiments/2026-11-30-three-mac-gpu-ane-4096.md)). A six-client split **stalled** 2026-12-01: M1 ANE never initialized under system pressure on 8 GB ([report](../experiments/2026-12-01-six-client-split-stall.md)); that is why default split is five clients. Five-client FedAvg is **measured** (test **26.04**; [report](../experiments/2026-12-01-five-client-split-4096.md)). Three-Mac `--mode ane` is **measured** (test **27.40**; M1 train loss ~10; [report](../experiments/2026-12-03-three-mac-ane-4096.md)). Packed local `gpu_ane` remains **unrun**.

## Placement (what runs where)

Reaffirms [decision 0005](0005-ane-only-placement.md).

| Client | Neural Engine | GPU (MLX) |
|---|---|---|
| `gpu` | nothing | 28× 4-bit QLoRA + embedding, head, loss, AdamW. M4 `bfloat16` base, M1 `float16` base. LoRA+AdamW float32 |
| `gpu_ane` (one node per Mac) | **last decoder block** (block 27), fp16 programs | blocks 0–26 4-bit QLoRA; embedding, head, loss, clip, AdamW |
| `ane` / split's ANE process | **all 28** decoder blocks | embedding, head, loss, clip, AdamW |

**Why not 28 ANE blocks inside `gpu_ane`:** a packed 512-token 28-block engine step was **769 ms vs 728 ms GPU** on the M4 MacBook Pro ([Phase 3](../../evidence/ane-only-training-phase3-2026-11-30/README.md)). Combined mode keeps the GPU 4-bit fast path for 27 blocks and uses the engine as an extra accelerator on the suffix, not a replacement for Metal. Engine and GPU still do not overlap (each block call synchronizes).

**Why not ANE head / AdamW:** vocabulary 151,936 exceeds the 65,536 axis limit; fp16 AdamW eps underflows ([0005](0005-ane-only-placement.md), [S76](../sources/S76.md)).

## Numeric formats (not M1-fp32 / M4-fp16 as accelerators)

Inspected: installed ANEForge 0.4.0 `_targets.native_streams` and `compile(..., compress=)`, plus [S57](../sources/S57.md) (fp16-only dataplane), ANEForge FAQ (no fp32 dataplane, no bf16), [S94](../sources/S94.md) (which encodings stream vs fold).

| Chip | ANE compute | Streaming weight encodings | What we compile |
|---|---|---|---|
| M1 (A13) | fp16 only | **int4** LUT and structured sparse. int8 **folds** to dense fp16 | `compress=int4` when `ane_compress: auto` |
| M4 (A16; not in the measured A13/A14 table, so full set) | fp16 only | int4, int8, sparse, blockwise | `compress=int8` when auto |
| M2 (A14), for completeness | fp16 only | int4, int8, sparse | int8 |

**Rejected:** fp32 ANE compute on the M1. The engine has no fp32 dataplane; ANEForge rejects fp32/bf16 graphs at construction ([S57](../sources/S57.md)). GPU `float32` on the M1 would **slow** the Metal path, not use the ANE. M4 GPU `bfloat16` stays on **GPU-only** clients; engine clients stay `float16` so activations match ANE I/O.

`compress=` forces ANEForge `opt=0` instead of the `routes` lowering used in Edmund's measured programs. Speedup vs dense fp16 bake is **source-reported / unmeasured** on these Qwen blocks.

## Split (two nodes per Mac)

`--mode split` is one Flower identity per `(machine, device)` pair. A six-client attempt (GPU+ANE on all three Macs) **never committed a round**. M1 ANE did not finish compile / never printed `ready` while the M1 GPU worker was already resident; the team attributes that to **system pressure** on 8 GB (no mactop on the failed ANE process). The coordinator waited 5/6 and did not average a smaller cohort. **Pivot:** `machines.m1-air.split.devices: [gpu]` — default **five** clients (`m4-pro-gpu`, `m4-pro-ane`, `m4-air-gpu`, `m4-air-ane`, `m1-air-gpu`). Restore six with `devices: [gpu, ane]`. Same K=32, 25 rounds, int8 wire, uniform **1/N** weights, N-way shards. M1 GPU keeps `grad_checkpoint`. One mactop per Mac.

## Local packed control

`macreduce federation local --mode gpu_ane|ane|split` is the no-Flower, no-int8, no-FedAvg counterpart. Default `--client` is the coordinator Mac's only identity in that mode. **Local `--mode split` is two independent trains** (GPU replica and ANE replica, separate `--output`); they do not average. `equal-steps` uses the **full** prefix on each. One replica that uses both chips is `--mode gpu_ane`. Half-data GPU / half-data ANE **FedAvg on one Mac** is not a preset (federated `split` is N Flower clients). GPU equal-steps test 24.37 is the packed GPU reference. ANE-train/GPU-eval on the Air: test **26.89**. Packed local scores in-process on the training placement. Coordinator MLflow eval metrics are published from `evaluations.jsonl` by the parent Tracker (open **Model training**, not GenAI).

## Observability

The 2026-11-29 GPU run missed M1 `system.jsonl` because sampling started only after MLflow connected. Change: `SystemSampler` starts on hello **without** a tracking URI; local `system.jsonl`, `system-summary.json`, and `steps.jsonl` are the record. MLflow remains the live view when `MACREDUCE_TRACKING_URI` is set. Signed round metrics now include windowed `sys_gpu_active_pct`, `sys_power_gpu_w`, `sys_power_ane_w`, `sys_memory_used_gb`, `sys_soc_temp_c`, and `energy_j` when samples exist. Missing mactop is a status string, never a zero.

## Revisit when

- A three-Mac `gpu_ane` run committed 25 rounds (test 28.17). Five-client split committed 25 rounds (test 26.04). Three-Mac `--mode ane` committed 25 rounds (test **27.40**; M4 sticky retries ~390; M1 train loss ~10). Do not average M1 ANE with M4 ANE until a local M1 ANE packed run learns. Do not retry 28-block ANE as a second replica on the M1.
- Packed-step time with `compress=int4`/`int8` is slower than dense bake on that Mac: set `ane_compress` off for that device.
- Split GPU-client step time with the ANE process running is much worse than GPU-only: revisit AdamW/head on CPU ([0005](0005-ane-only-placement.md)).
