---
title: "Packed single-Mac ANE 4,096-line control, 800 steps, GPU eval"
type: experiment
status: measured
updated: 2026-11-30
sources: []
---

# Packed single-Mac ANE 4,096-line control, 800 steps, GPU eval

## Question and preregistered hypothesis

Does 800 packed union steps with **all 28 decoder blocks on the Neural Engine** reach GPU packed-local held-out perplexity ([24.37 test](2026-11-30-packed-local-4096.md)) when the adapter is scored with the same GPU mlx-lm eval? Phase 2 on an M4 Pro said 300 warmup steps stayed within 1% of GPU loss ([backprop](2026-11-30-ane-only-backprop.md)). Falsify if full test is clearly worse than 24.37 on the same splits.

## Reproduction

M4 Air 24 GB. Command: `macreduce federation local --mode ane --data-size 4096 --output runs/packed-local-4096-ane`. Placement at ready: `device=ane`, 28 blocks, `ane_compress=int8`, `compute_dtype=float16`, mask `0x4`. 813 packed rows, 25×32, no FedAvg. Eval child was the **GPU** mlx-lm path (pre-fix). Run `df71bf8f-8d91-4ba3-8fd0-2106f0a3cd94`, MLflow `f64080c6…`, 231/0 sends. Artifacts: `runs/packed-local-4096-ane/data-4096/` (git-ignored). Val/test `split_sha256` match the GPU packed control.

**Confound (measured):** `sys/on_ac_power` is 0 on all 858 samples; battery 50% → 28%. GPU eval process ran concurrently with training.

## Results (measured)

| Metric | ANE train + GPU eval | GPU train + GPU eval |
|---|---:|---:|
| Val subset v0 | 61.74 | 61.74 |
| Val subset v25 | 26.11 | 23.70 |
| Full val v25 | **27.89** | **25.20** |
| Full test v25 | **26.89** | **24.37** |
| Train loss v25 (not held-out) | 3.028 | 2.955 |
| Train loss min | 2.829 at v16 | 2.760 |
| Compute sum | 795 s | 941 s |
| Quiet round (no subset overlap) | ~24–28 s | ~23–31 s |
| Peak MLX bytes | **0.80 GB** | **2.28–2.30 GB** |
| System energy (mactop, whole Mac) | 34.2 kJ / 1865 s | not compared here |

Subset path: 61.74 → 29.53 → 27.21 → 26.34 → 26.23 → 26.11 (still falling, **not** to 23.70). Full val 483 s, test 525 s (GPU eval). System-wide means: GPU 6.85 W, ANE 0.56 W (median ANE 0 W — eval windows), GPU active 85%, SoC 82 °C (peak 104 °C), process-unrelated RAM ~21 GB / swap ~18 GB.

## Interpretation

**Supported:** 28-block ANE training on the Air **runs** and finishes 800 steps. MLX working set is ~3× smaller than 4-bit GPU QLoRA. GPU scoring of that adapter is **+2.52 test / +2.69 val ppl** vs GPU training — the Phase-2 300-step loss match does **not** hold at this budget on this Mac.

**Not supported:** ANE as a quality substitute for GPU packed local; ANE as a power win on this log (GPU eval + GPU head dominate watts); 28-block as a step-time win (quiet rounds match GPU).

**Confounded:** battery, concurrent GPU eval, fp16 head vs GPU-local bf16 base, cotangent retries (peaks 64→4 in the log).

Keep 24.37 as the packed GPU reference. Do not replace these eval rows with ANE-forward scores if the comparison to 24.37 is the point.
