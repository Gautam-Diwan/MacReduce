# Completed M1 Air 8 GB GPU and hybrid baselines

Measured local Qwen3-0.6B QLoRA runs, audited November 16, 2026. Both arms
completed 12,288 optimizer updates and full validation/test evaluation. This
report contains completed baseline evidence only; it adds no training code.

## Recipe and results

Apple M1 MacBook Air, 8 GB unified memory, macOS 27.2.1; Python 3.12,
MLX 0.32.4, mlx-lm 0.32.2 and ANEForge 0.4.0. Both arms use pinned
`mlx-community/Qwen3-0.6B-4bit` and Salesforce WikiText-2 raw v1, first 4,096
nonempty training records, three epochs, batch 1, accumulation 1, sequence cap
512, gradient checkpointing off, seed 0, rank-8 LoRA, scale 2, AdamW, and the
300-step warmup/cosine schedule. Exact revisions and settings are in the configs.
Validation and test use all 2,461 and 2,891 records respectively, batch 1.

| Measured | GPU | GPU + ANE |
|---|---:|---:|
| Initial full test perplexity | 64.233305 | 64.233305 |
| Final full test perplexity | 23.323357 | 23.323607 |
| Final checkpoint step | 12,288 | 12,288 |
| Validation PPL at iterations 4095 / 8191 / 12287 | 21.2919 / 22.0342 / 23.7330 | 21.3033 / 22.0447 / 23.7351 |
| Peak MLX allocation, decimal GB | 2.186 | 4.260 |
| Recorded median step latency, ms | 448.337 | 572.477 |
| Recorded invocation duration, seconds | 7,353.949 | 9,431.140 |
| Resumed from update | 2,000 | 500 |
| New updates in recorded invocation | 10,288 | 11,788 |
| Supervisor exit code | 0 | 0 |

Configs: [GPU](../../../configs/M1_8GB/gpu_baseline.yaml) and
[hybrid](../../../configs/M1_8GB/gpu_ane_baseline.yaml).
Results: [GPU summary](summaries/gpu.json), [hybrid summary](summaries/gpu_ane.json).

## Validation curves

The saved validation series are copied numerically without adding earlier
history: [GPU](validation/gpu.json), [hybrid](validation/gpu_ane.json).
The trainer logs validation immediately before the last update of each epoch.
Both curves rise after epoch one; completion of three epochs does not establish
that the final checkpoint generalizes best.

![GPU validation perplexity](figures/gpu-validation-perplexity.png)

![GPU plus ANE validation perplexity](figures/gpu_ane-validation-perplexity.png)

## Implementation provenance and limitations

- These measurements used the historical M1 implementation archived at
  [e0e694b](https://github.com/shreyaNagunuri/MacReduce/tree/e0e694b916db352a9cd43c54941ffda3157859c1),
  including ANE RMSNorm/LoRA factor repairs, optimizer recovery, RNG isolation,
  pinned dataset verification and resource supervision. This is an archived
  implementation/evidence reference, not a recorded exact commit at run launch.
  Those implementation changes are outside this baseline PR. These are not
  measurements of current main, and identical results on current main are untested.
- The two YAML files are normalized records of the completed invocations.
  Absolute local paths are made project-relative. Their checkpoint references
  identify the recorded resumes; these local checkpoints are not included.
  The hybrid's historical validation-report path is omitted from the YAML;
  [the archived numerical report](https://github.com/shreyaNagunuri/MacReduce/blob/e0e694b916db352a9cd43c54941ffda3157859c1/evidence/m1-hybrid-validation-2026-11-10/README.md)
  documents forward, adapter-gradient and GPU-prefix-gradient checks. The YAML
  records historical resource policies; this PR does not add their supervisor.
  These files alone are not a self-contained replay or a fresh-run launch recipe.
- Timings cover unequal resumed segments, repeated evaluation and different
  background conditions. They do not establish end-to-end speedup or a controlled
  M1-versus-M4 comparison. Peak MLX allocation is not total memory; the 2 GiB
  allocator setting was not a hard process cap.
- The hybrid runs GPU blocks 0–26 and ANE block 27. The recorded resumed segment
  has 19,171 ANE forward and 11,788 backward calls, device mask `0x4`.
  The saved M1 ANE power channel was unvalidated; energy remains unavailable.
  Mask/call checks do not fulfill the proposal's independent power/compute-plan gate.
- Batch/accumulation 1/1 adapts the proposal's 8/2 recipe. These are local AdamW
  baselines, not FedAvg, all-reduce, separate ANE clients or a multi-Mac experiment.
  This pair does not establish statistical significance or a hardware-only comparison.

## Artifact integrity

[Artifact manifest](artifact-manifest.json) records SHA-256 and byte counts for
all eight data/config/plot artifacts, plus original-source paths and hashes.
Summaries are derived, path-free records; plots are byte-for-byte copies.
Original source evidence remains unchanged in the archived revision and local
backup. No model/optimizer arrays, training text, terminal transcripts, resource
dumps or interrupted-attempt history are included in this PR.
