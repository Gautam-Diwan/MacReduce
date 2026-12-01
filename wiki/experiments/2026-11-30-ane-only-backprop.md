---
title: "All 28 Qwen3 blocks on the Neural Engine: backprop correctness"
type: experiment
status: measured
updated: 2026-11-30
sources: []
---

# All 28 Qwen3 blocks on the Neural Engine: backprop correctness

Raw artifacts, scripts, code revisions and exact scope are in [the evidence report](../../evidence/ane-only-training-2026-11-30/README.md). Everything below was measured on one M4 MacBook Pro 16 GB (Mac16,1, base M4, macOS 15.7.9) on branch `edmund/ane-only-training`, unless a line says otherwise.

## Question and acceptance criteria

Can QLoRA training of Qwen3-0.6B run every decoder block on the Neural Engine, with a correct backward pass in every block? The head, loss and AdamW stay on the GPU ([decision 0005](../decisions/0005-ane-only-placement.md) records why and what it costs). Two acceptance criteria were fixed on 2026-11-30, after the underflow sweep below but before the final training run:

1. Over 5 training states × 3 packed 512-token rows, at least 99% of LoRA-gradient factors reach cosine 0.99 against MLX float32, and no factor falls below 0.9 unless it is listed as a known exception.
2. Over 300 warmup steps of the baseline recipe, every 10-step mean training loss stays within 1% of the GPU's.

## Design (as of `c43a235`, rebased as `5de9270`; [hash map](../../evidence/ane-only-training-2026-11-30/README.md#commit-hashes-after-the-rebase-2026-11-30))

- Design decision: one compiled forward and one compiled backward program per block, chained by one `mx.custom_function` per block. Each backward program recomputes its block's forward and returns `d_hidden` plus the 14 LoRA gradients.
- The host rescales the upstream cotangent before each backward call. The ladder starts at peak 256 and steps down by 4 after a nonfinite result. With one block, short sequences use buckets; with more blocks only 512 is compiled. Code: `src/macreduce/ane/{stack,backprop,qwen_block}.py`.

## Results

- **Feasibility.** All 28 blocks compile, in 72–80 s. Their forward cosine is at least 0.99994. The engine takes about 128 ms forward and 342 ms backward per 512-token row.
- **One-block parity.** With one block, the per-block refactor reproduced the earlier single-suffix code bit for bit (1,182 arrays).
- **LoRA-A underflow.** At cotangent peak 1, the engine-side LoRA-A gradient underflowed while B was small. Ten steps into training, the minimum cosine was −0.27 to 0.12, and 193 of 392 factors were below 0.99. At peak 256 the minimum was 0.990–0.997 at step 10, and 1–5 of 28 blocks per row overflowed and retried.
  - This also affected the existing one-block `gpu_ane` path. Block 27 alone measured 0.69–0.76 at step 10.
- **Residual error 1: block 2 `down_proj.lora_a`.** Its cosine was 0.96 on one row.
  - Fed exact inputs, the engine computes this block exactly.
  - The error is the upstream gradient at token 0, the massive-activation position, amplified about 640 times.
  - GPU bf16 scores 0.81 on the same factor and row. This is a known exception inherent to the model and is not caused by the engine (inferred from these measurements).
- **Criterion 1: met.** The engine reached 99.80% with a minimum of 0.9615. GPU bf16 reached 99.47% with a minimum of 0.8077. This was measured on the same code path before commit `c43a235`, not rerun on it.
- **Criterion 2: met.** The worst 10-step window differed by 0.839%. Validation loss ended at 2.5973 on both. The median step was 0.776 s on the engine and 0.746 s on the GPU (bf16, without `mx.compile`). About 12.8% of block backward calls fell back from peak 256.
- **Engine numerics.** On this M4, fp16 overflow in multiply, matmul, add and `reduce_sum` produces inf, not saturation. A `compile_multi` port that only echoes an input reads back zeros.

## Interpretation, limitations and next step

- **Supported.** On this Mac, gradients from all 28 engine blocks are at least as close to float32 as the GPU bf16 path's on the rows tested. A 300-step run matches GPU training.
- **Not supported.** Any claim about the M4 Air, the M1, longer training, or federation with engine clients.
- **Unknown.** Which blocks retry.

## Phase 3 follow-up: trainer config and step time (2026-11-30)

Measured on the same Mac. Details are in [the Phase 3 evidence](../../evidence/ane-only-training-phase3-2026-11-30/README.md).

- **Config.** `placement.ane_layers` and `placement.ane_buckets` now reach the trainer from YAML.
- **Smoke run.** The 500-step smoke run with all 28 blocks on the engine matched the block-27 smoke run within 1%:
  - Validation loss at step 500: 3.1742 against 3.1767.
  - Test perplexity: 23.015 against 23.088.
  - It took 698 ms per step against 234 ms, because unpacked rows are padded to 512.
- **One step, packed 512-token rows: 769 ms in total.** This answers the open question about where the step time goes.
  - Engine execution: 475 ms.
  - GPU head and loss: 164 ms.
  - Glue and conversions: about 82 ms.
  - AdamW: 38 ms.
  - GPU only, without `mx.compile`, takes 728 ms.

Next:

- Phase 4: a federation mode with engine clients, coordinated with the federation owner.
- Optional speed work:
  - Shorter buckets or packed rows for the local trainer.
  - Per-block dynamic cotangent scaling.
  - Forward taps instead of recompute.
  - Fewer host copies.
