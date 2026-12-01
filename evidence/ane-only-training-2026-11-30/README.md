# All 28 Qwen3-0.6B decoder blocks on the Neural Engine: backprop correctness

Collected 2026-11-28 to 2026-11-30 on one M4 MacBook Pro 16 GB (Mac16,1, Apple M4, macOS 15.7.9). Branch `edmund/ane-only-training`. Python 3.12, MLX 0.32.4, mlx-lm 0.32.2, aneforge 0.4.0, numpy 2.5.4 (Accelerate BLAS). Model `mlx-community/Qwen3-0.6B-4bit` at revision `73e3e38d…`, with rank-8 LoRA (scale 2) on all 7 projections of all 28 blocks. Exact versions and the code revision behind each artifact are in [environment.json](environment.json). The team's client name for this Mac is `m4-pro-gpu`. The chip is a base M4, not an M4 Pro.

Everything here is **measured locally** on this one Mac unless a line says otherwise. The M4 MacBook Air 24 GB and the M1 MacBook Air 8 GB were not tested.

## What runs where

| Part of a training step | Device |
|---|---|
| Embedding, final norm, LM head, loss, gradient clipping, AdamW (fp32 LoRA) | GPU (MLX) |
| Every decoder block, forward and backward, including the LoRA forward and the LoRA gradients | Neural Engine: one forward and one backward program per block, device mask `0x4`, fp16 |
| Moving tensors between MLX and the engine, padding, cotangent scaling and unscaling, the overflow check and retry decision, summing per-row LoRA gradients | CPU |

Each block is its own `mx.custom_function`, chained in a Python loop, so MLX autograd hands each block's backward that block's input and cotangent. The backward program recomputes the block forward from its input. See `src/macreduce/ane/{stack,backprop,qwen_block}.py` at `c43a235`.

## Results

### Phase 0: feasibility (code `9c6edd6`, script [all_layers.py](scripts/phase0-data/all_layers.py.txt))

- All 28 per-block forward and backward programs compiled at sequence 512, in 72.1 s (median 2.55 s per block). System memory in use rose from 5.57 GiB to 8.28 GiB. Process RSS is not a reliable measure here. Source: [all_layers_report.json](phase0/all_layers_report.json).
- On three packed rows with the step-4096 adapter, against an MLX float32 per-block reference:
  - Every forward and backward stayed finite at cotangent peak 1.
  - Forward cosine was at least 0.99994.
  - The minimum `d_hidden` cosine was 0.9896.
  - The minimum per-block median LoRA cosine was 0.9908.
  - Activations peaked at 5,795.
  - The engine took about 128 ms forward and 342 ms backward per 512-token row.
- [compile_and_cpu_timing.json](phase0/compile_and_cpu_timing.json) is the first run. Its compile and CPU timings are valid:
  - Embedding 0.83 ms.
  - AdamW 26.3 ms on the MLX CPU stream.
  - LM head plus loss, forward and backward, 19.8 s on the MLX CPU stream. This is why the head stays on the GPU.

  Its per-row evaluation failed on a script bug (`.item()` on a list). The bug was fixed before the second run.

### Phase 1: one program per block (code `739fa42`, script [phase1_check.py](scripts/phase1-data/phase1_check.py.txt))

- With one block, the refactor reproduced `9c6edd6` bit for bit: 1,182 loss and gradient arrays over rows in the 64, 256 and 512 buckets. The arrays were not retained here, because they total tens of MB; the script regenerates them.
- With all 28 blocks on the engine, at peak 1, against the GPU (bf16) model, the per-block minimum LoRA cosine was at least 0.946. Three AdamW steps tracked a GPU control within about 0.001 per step. Sources: [check28_739fa42_peak1.json](phase1/check28_739fa42_peak1.json) and [gpu_control.txt](phase1/gpu_control.txt).
- [order.txt](phase2/diagnostics/order.txt): two chained `mx.custom_function`s run forward in loop order and their VJPs in reverse. Each VJP receives its own input. The gradients match plain MLX to 3e-7.

### Phase 2: LoRA-A underflow and the peak ladder

Script [lora_a_scan.py](scripts/ane-only-phase2-data/lora_a_scan.py.txt), raw output [scan.json.gz](phase2/scan.json.gz) and [scan.log](phase2/scan.log).

- **Setup.** Code `33987d2`, with LoRA gradients on the engine. The ladder is replaced at run time by patching `backprop.BACKWARD_PEAKS`.
- **Training states:**
  - Steps 10 and 50: freshly trained on the GPU with the baseline warmup. These adapters were not retained, and the script regenerates them.
  - Step 500 (smoke run), and steps 4096 and 12288 (`evidence/M4_16GB/gpu_ane/2026-11-10T02-03-55`).
- **Rows and reference.** Three packed rows per state. The reference is MLX float32: non-quantized parameters cast to float32, with the 4-bit base dequantized in float32.

| State | Peak 1: min LoRA cosine / factors < 0.99 (of 392) | Peak 256: min / < 0.99 | Peak 256 retries per row |
|---|---|---|---|
| step 10 | −0.27 to 0.12 / 193–195 | 0.990–0.997 / 0 | 2 |
| step 50 | 0.018–0.79 / 111–146 | 0.965–0.992 / 0–9 | 1–5 |
| step 500 | 0.75–0.96 / 25–96 | 0.992–0.996 / 0 | 3–4 |
| step 4096 | 0.886–0.954 / 9–49 | 0.962–0.998 / 0–3 | 2–3 |
| step 12288 | 0.957–0.973 / 6–42 | 0.992–0.996 / 0 | 2–3 |

- **Cause (inferred from the sweep).** At peak 1 the rank-8 product `g @ B.T` underflowed fp16 while LoRA B is small. Peaks 4, 16, 64 and 1024 are also in the raw file. Starting at 1024 retried 10–21 blocks per row and gained no accuracy over 256.
- **Superseded variant.** [host_fp32_lora_grads.patch](phase2/host_fp32_lora_grads.patch) computed the LoRA gradients in float32 on the CPU from exported projection inputs and output gradients. Results: [scan_host_fp32.json.gz](phase2/scan_host_fp32.json.gz) and the `check28_host_fp32_*.json` files. It fixed step 10 at peak 1 (min 0.990), but some output gradients still underflowed at peak 1. It was dropped because the goal is to keep computation on the engine.
  - While building it we found that a `compile_multi` port that only echoes a program input reads back zeros. The down projection's output gradient is the upstream itself.

### Residual error 1: block 2 `down_proj.lora_a`

Script [residual1.py](scripts/ane-only-phase2-data/residual1.py.txt), output [residual1.json](phase2/residual1.json). Code `c43a235`, step 4096, row 0.

| Experiment | Cosine against float32 |
|---|---|
| E2: deployed path | 0.9615 |
| E1: block 2 on the engine, fed the exact float32 input and upstream | 1.0000 at peaks 256 and 16; 0.9989 at peak 1 |
| E1c: exact input with the upstream the engine chain delivered | 0.9616 |
| E3: float64 host formula with that upstream | 0.9615 |
| E3b: the same, with only token 0's upstream replaced by the exact value | 0.9992 |

- Token 0 is the massive-activation position. Its `act` is 1,184 to 2,988, against a median of about 1.8, and it carries 90–99% of this gradient's norm.
- Its upstream relative error, 3.6%, is typical of all tokens; this position amplifies it.
- On the same rows, **the GPU bf16 path scores 0.8077** on this factor: [gpu_bf16_baseline.json](phase2/gpu_bf16_baseline.json), script [gpu_bf16_baseline.py](scripts/ane-only-phase2-data/gpu_bf16_baseline.py.txt).
- Conclusion (inferred): the factor is ill-conditioned for the model, not made worse by the engine.

### Acceptance criteria (approved 2026-11-30)

1. **Numerics.** Over 5 states × 3 rows, at least 99% of LoRA factors must reach cosine 0.99, and no factor may fall below 0.9. **Met:**
   - Engine at peak 256: 5,868 of 5,880 factors (99.80%), minimum 0.9615.
   - GPU bf16: 5,849 of 5,880 (99.47%), minimum 0.8077.
   - Limitation: this was measured on `33987d2` with the run-time patch, not rerun on `c43a235`. It is the same code path.
2. **Training.** Over 300 warmup steps, every 10-step mean loss must stay within 1% of the GPU. Script [criterion2.py](scripts/ane-only-phase2-data/criterion2.py.txt), raw files `criterion2_{gpu,ane,compare}.*`. **Met.**
   - Same seed and same 300 packed rows, baseline recipe (AdamW, weight decay 0.01, clip 1.0, cosine with a 300-step warmup from 1e-7 to 1e-4).
   - Worst window: 0.839% at steps 11–20. Below 0.2% from step 31 on.
   - Validation loss over 32 packed rows: GPU 3.2752 → 2.5973; engine 3.2770 → 2.5973.
   - Median step: GPU 0.746 s (bf16, without `mx.compile`); engine 0.776 s.
   - Of 8,400 block backward calls, 7,326 ran at peak 256, 949 at 64 and 125 at 16, for 1,199 retries. The per-block breakdown was not recorded.

### Overflow behaviour and host cost (`c43a235`, rerun 2026-11-30)

- [saturate.txt](phase2/diagnostics/saturate.txt) and [saturate_reduce.txt](phase2/diagnostics/saturate_reduce.txt):
  - On this engine, fp16 overflow produces inf; it does not saturate. Multiply overflows above 65,504, and `linear` (matmul) is already inf at 40,000. `add` and `reduce_sum` overflow to inf.
  - `reduce_mean` stays correct when the sum would exceed fp16.
  - So the ladder's finite check catches overflow for these ops. Other ops were not tested.
- [overflow.txt](phase2/diagnostics/overflow.txt): `rms_norm` forward and backward match float64 with a channel at 200, 300, 1,000 or 5,800.
- [glue_cost.txt](phase2/diagnostics/glue_cost.txt): host glue around one block's backward takes about 0.7 ms per row. This is a synthetic micro-benchmark. For 28 blocks that is about 20 ms per step (inferred).

## Commit hashes after the rebase (2026-11-30)

The branch was rebased onto `origin/main` at `36a7f95`, so every branch commit got a new hash. The text above keeps the hashes the measurements were made on. For each pair below, `src/macreduce/ane`, `src/macreduce/train`, `main.py`, the ANE tests, `configs/M4_16GB` and this evidence are identical (checked with `git diff`). Only the main history underneath changed. The old commits remain in the pull request's force-push history.

| Measured on (before rebase) | Same code after rebase |
|---|---|
| `9c6edd6` | `9b8703d` |
| `739fa42` | `51d6f69` |
| `33987d2` | `67d8f23` |
| `c43a235` | `5de9270` |
| `6ed2a1f` | `485171d` |
| `a847b15` | `03853fa` |
| `38fae1c` | `5216d07` |
| `092d12a` | `5385169` |
| `ca32e46` | `ae9ac41` |
| `8279a75` | `985b980` |
| `ba6f8bb` | `86965e6` |

## Compressed raw files

The two sweep outputs are single-line JSON files of 4.8 MB and 1.6 MB. A page that tries to render them as a diff can hang. They are stored gzip-compressed (`gzip -9 -n`) with unchanged content. Read them with `gunzip -k` or Python's `gzip.open`. SHA-256 of the decompressed JSON:

- `phase2/scan.json`: `cacec93ce18e37a36b1cac93ae43e336e4c4f4cd546416981b444fd3347a8ac2`
- `phase2/scan_host_fp32.json`: `504b6f7dec89a0106292d016c5fc7ef2e5de704cee000b72058913a2febf93b8`

The logs and scripts keep the paths they were run with.

## Limitations and unknowns

- Only one Mac was tested. M4 Air and M1 numerics, compile limits and memory are **unknown**. The M1 runs an older engine generation and has 8 GB.
- Three rows per state. Cosine against float32 measures gradient direction; magnitude ratios are in the raw files.
- The GPU comparisons use bf16 without `mx.compile`. The federation GPU worker on this Mac ran 32 steps in 21.3 s, about 0.67 s per step.
- Memory figures are system-wide and noisy. Whether the backward programs keep host weight copies alive was not measured.
- About 0.4 s of each engine step falls outside the engine's own compute. That time is not broken down.
- An early tiny-model test showed one-block `down_proj.lora_b` near cosine 0.97 at both peak 1 and peak 256. Its cause is not diagnosed. The test does not assert it.
- Not ANE-only: the head, loss and AdamW stay on the GPU by design.

## Reproduce

Run from the repository root on branch `edmund/ane-only-training`, with `uv sync --extra cpu --extra mlx --extra serve --extra ane --extra federation --extra dev`. The scripts are stored as `.py.txt` so the repository-wide `ruff check .` (and the team pre-commit hook) does not lint these as-run copies; copy the `scripts/` folder elsewhere and rename each file back to `.py` before running. They keep the directory layout of the git-ignored `note/` folder they were run from. Their docstrings give each command; replace `note/` with `evidence/ane-only-training-2026-11-30/scripts/` and choose new output paths. Hardware runs need the Neural Engine and take about 1–10 minutes each.
