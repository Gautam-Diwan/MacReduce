---
title: "Decision 0005 ANE-only placement: decoder blocks on the Neural Engine, the rest on the GPU"
type: decision
status: active
updated: 2026-11-30
sources: ["S58", "S70", "S76"]
---

# Decision 0005 ANE-only placement: decoder blocks on the Neural Engine, the rest on the GPU

**Decision (2026-11-29 by Edmund Hsu, reaffirmed 2026-11-30):** the ANE-only trainer (`placement.ane_layers: 28`) and the federation `ane` device run all 28 Qwen3-0.6B decoder blocks on the Neural Engine. That covers each block's forward and backward, the LoRA forward and the LoRA gradients. Embedding, final norm, LM head, loss, gradient clipping and AdamW stay on the GPU through MLX. The CPU only moves tensors between MLX and the engine, scales and checks cotangents, and sums per-row LoRA gradients. So "ANE-only" means every decoder block on the engine, not every operation.

Measured numbers come from one M4 MacBook Pro 16 GB. See [the Phase 0–2 evidence](../../evidence/ane-only-training-2026-11-30/README.md) and [the Phase 3 step profile](../../evidence/ane-only-training-phase3-2026-11-30/README.md).

## Options per part

| Part | On the Neural Engine | On the CPU | On the GPU (chosen) |
|---|---|---|---|
| Embedding (gather 512 rows of a 151,936 × 1,024 table) | No benefit for a lookup. The [ANEForge lookup](../queries/aneforge.md) records that a gather on a pre-A16 engine saturates above 4,094 ([S58](../sources/S58.md), [S70](../sources/S70.md)), and token ids reach 151,935, so a workaround would be needed (inferred) | 0.83 ms, MLX CPU stream (measured) | 4.1 ms per step, including the wait it forces on pending GPU work (measured) |
| Final norm + LM head + loss, forward and backward | The vocabulary (151,936) is larger than the 65,536 per-axis limit noted in the installed ANEForge 0.4.0 `_repeat_kv` docstring (code inspected), so at least 3 vocabulary tiles are needed, with a host-combined two-pass softmax. Tail probabilities fall below fp16's normal range, so the loss gradient needs its own scaling. The tied head adds about 0.6 GB of baked weights for forward and backward. Estimated 80–110 ms per step at the engine's measured 3–4 TFLOPS. All of these are inferred. ANEForge tiles a head on the engine for inference (`LlamaPrefill`, code inspected) and has `af.softmax_cross_entropy` ([S76](../sources/S76.md)), but neither is a training head over this vocabulary | 19.8 s per step on the MLX CPU stream (measured). A dequantized Accelerate path was estimated at 0.2–0.3 s and not measured | 163.6 ms per step, 21% of a 769 ms packed step (measured) |
| Gradient clip + AdamW | ANEForge has an on-engine Adam (code inspected), but it computes in fp16. There eps 1e-8 rounds to 0, so a zero gradient (LoRA-A at initialisation, when B = 0) gives 0/0 = NaN. That failure was reproduced on the team's fp16 path; the team kept LoRA and AdamW in float32 (`87237d3`). fp16 master weights also cannot hold updates of learning rate × gradient relative to weights near 0.03 (inferred). The team rule is LoRA + AdamW in float32 on every Mac (`configs/federation.yaml`) | 26.3 ms, MLX CPU stream (measured) | 37.6 ms per step (measured) |

## Cost of the choice

- **GPU time.** The GPU is busy for about 205 ms of each 769 ms packed step: embedding, head and loss, and AdamW. That is about 27% (parts measured, share inferred). The engine and the GPU never overlap, because every block call synchronizes.
- **Split mode.** The `ane` client's GPU share competes with the `gpu` client on the same Mac. That contention has not been measured. A concurrent split preflight on 16 GB raised system-wide used memory by about 7.1 GiB ([Phase 4 record](../../evidence/ane-only-training-phase4-2026-11-30/README.md)).
- **Precision.** The head and the loss run in the client's GPU compute dtype (float16 for engine clients in federation).

## Revisit when

- **GPU contention.** A sustained `split` run shows that the `ane` client's GPU work slows the `gpu` client noticeably. Measure the GPU client's step time with and without the `ane` client.
- **A fully free GPU.** If the GPU has to be left entirely free, move clip + AdamW (about 26 ms in float32) and the embedding to the CPU first, because they are cheap. The head comes last.
- **Head support.** ANEForge gains a training head for large vocabularies, or the model changes to a smaller vocabulary.

## Where it lives

- `src/macreduce/ane/stack.py`: `run_model` runs the embedding and final norm in MLX and the blocks through per-block `mx.custom_function`.
- mlx-lm's `default_loss`: the head and loss.
- `src/macreduce/train/loop.py` and `src/macreduce/federation/backend.py`: clipping and AdamW.
- `src/macreduce/federation/plan.py`: the `ane` device and mode.
- [Experiment report](../experiments/2026-11-30-ane-only-backprop.md).
