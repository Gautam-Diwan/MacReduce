# ANE-only training, Phase 3: trainer config and the time of one step

Measured 2026-11-30 on the M4 MacBook Pro 16 GB (Mac16,1, base M4, macOS 15.7.9), branch `edmund/ane-only-training`. Environment and Phase 0–2 results are in [ane-only-training-2026-11-30](../ane-only-training-2026-11-30/README.md).

## Trainer config

`placement.ane_layers` and `placement.ane_buckets` now reach the Neural Engine placement. The path is `main.py`, then `run_curve`, then `run_lora(ane=AnePlacement(...))`, then `train_checked`, then `enable_ane_suffix(layers=, buckets=)`.

- The options are refused unless `placement.mode` is `gpu_ane`.
- When they are absent, the old one-block placement applies unchanged.
- Test suite: 120 passed, 12 skipped. Ruff is clean.

The 500-step smoke run with `ane_layers: 28`, [smoke_ane28.yaml](../../configs/M4_16GB/smoke_ane28.yaml), is recorded in [the M4 16 GB report](../M4_16GB/README.md#smoke-run-with-all-28-blocks-on-the-neural-engine). It met its acceptance bar:

- Validation loss at step 500: 3.1742 against 3.1767.
- Test perplexity: 23.015 against 23.088.
- Both are within 1% of the block-27 smoke run.

## Where one step's time goes

Script [step_profile.py.txt](scripts/ane-only-phase3-data/step_profile.py.txt), raw output [step_profile.json](step_profile.json).

- **Setup:** step-500 smoke adapter, AdamW, 3 warm-up steps, then 10 measured steps per case. The table gives medians in ms.
- **What is wrapped:** the aneforge C calls (`set_input`, `execute`, `get_output`), aneforge `Model.__call__` and `MultiModel.__call__`, and `SuffixEngine._rows` (everything inside one block's MLX custom function).
- **GPU time inside the blocks:** `stack._host` forces pending GPU work in two places, so those two calls are reported as GPU time:
  - The first host copy in block 0's forward runs the embedding.
  - The cotangent copy in block 27's backward runs the final norm, head and loss, forward and backward.
- **Derived rows:** these subtract other medians, so they are approximate.

| Part of one step | 28 blocks, packed 512-token rows | 28 blocks, 70–90-token rows padded to 512 |
|---|---|---|
| **Step total** | **769.3** | **612.8** |
| Engine execution (`c_execute`, 58 calls including about 2 retries) | 474.7 | 468.5 |
| GPU final norm + head + loss, forward and backward | 163.6 | 39.2 |
| Our Python glue in the block functions (derived): padding, scaling, checks, telemetry, MLX arrays | ≈ 42.9 | ≈ 29.9 |
| GPU clip + AdamW | 37.6 | 38.3 |
| MLX → numpy copies, excluding the two forced GPU waits | 19.5 | 14.3 |
| aneforge fp32 ↔ fp16 casts (derived: `__call__` minus C calls) | ≈ 12.9 | ≈ 11.1 |
| Copies into and out of engine buffers (`set_input` + `get_output`) | 6.1 | 5.9 |
| GPU embedding | 4.1 | 0.8 |
| Outside the block functions and optimizer (derived): MLX graph building, Python | ≈ 7.9 | ≈ 4.8 |

- **GPU only.** The same packed rows on the GPU only (bf16, without `mx.compile`) take 728.3 ms per step, of which the optimizer is 62.2 ms. The 28-block engine path is about 6% slower than that. The federation GPU worker on this Mac, which used `mx.compile`, logged 20.3 s for 32 steps, about 0.63 s per step. That is a different run, so the comparison is rough.
- **Padding.** With 84-token rows the engine still executes the full 512-token programs (468.5 ms), while the GPU head and loss shrink with the real tokens (39.2 ms). Padding waste is therefore an engine-side cost of the unpacked local trainer. Federation packs rows to 512 and does not pay it.
- **The GPU's share.** With packed rows the GPU is busy for about 205 ms of each 769 ms step: embedding, head and loss, and optimizer. The engine and the GPU do not overlap, because every block call synchronizes. For a GPU client running beside an engine client, this split leaves the GPU free about 73% of the engine client's step (inferred).

## Limitations

- One Mac, one adapter state, 10 steps per case.
- The medians of the parts do not sum exactly to the median step.
- Engine execution was not split into forward and backward, or into recompute and gradient work. The forward `Model.__call__` total of 132 ms bounds the forward share.
- The per-block retry distribution was not recorded.
- The script loads the step-500 adapter from the git-ignored smoke run directory. For timing purposes any adapter will do.

The script is stored as `.py.txt` so the repository-wide `ruff check .` does not lint this as-run copy. It imports `phase1_check` from the Phase 0–2 evidence scripts. To run it, copy both script folders, rename the files to `.py`, and keep their relative layout.
