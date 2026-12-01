# ANE-only training, Phase 4: Neural Engine clients in the Flower federation

Measured 2026-11-30 on the M4 MacBook Pro 16 GB (Mac16,1, base M4, macOS 15.7.9), branch `edmund/ane-only-training` after merging `origin/main` at `e935ce5`. Earlier phases: [Phases 0–2](../ane-only-training-2026-11-30/README.md) and [Phase 3](../ane-only-training-phase3-2026-11-30/README.md).

## What changed

| Mode | Clients per Mac | Placement |
|---|---|---|
| `gpu` | 1 (`<mac>-gpu`) | All on the GPU (unchanged) |
| `gpu_ane` | 1 (`<mac>-gpu_ane`) | Blocks 0–26 on the GPU, block 27 on the Neural Engine. The code is unchanged, but it now gets the branch's per-block engine and the peak-256 ladder |
| `ane` (new) | 1 (`<mac>-ane`) | All 28 decoder blocks on the Neural Engine. Embedding, head, loss and AdamW on the GPU |
| `split` | 2 (`<mac>-gpu`, `<mac>-ane`) | A GPU client and an `ane` client, each its own process. Previously refused at startup because the `ane` device did not exist |

- The `ane` device was a `BackendUnavailable` stub. It now enables `enable_ane_suffix(layers=<all blocks>)`.
- Engine clients must use `compute_dtype: float16`; `configs/federation.yaml` adds `ane` overrides to each machine.
- Preflight requires the engine forward and backward to run, and `placement()` reports the device, `gpu_blocks` and backward retries.
- Two stale opt-in hardware assertions in `tests/test_remote_federation.py` were fixed. These failures predate this change and also hit the `gpu` device:
  - The reference schedule's 300-step warmup is refused for the 2-update test, so the test now uses a constant rate.
  - The test expected LoRA in float16, but LoRA stays float32 since `87237d3`.

## Results

- **Tests.** Default suite: 141 passed, 13 skipped ([pytest_default.txt](pytest_default.txt)). Opt-in resident-client hardware test, with setup, one round, save, restore and an identical resumed round: 4 passed, for `gpu` (two batch shapes), `gpu_ane` and `ane` ([pytest_resident_mlx.txt](pytest_resident_mlx.txt)).
- **`ane` preflight** with the real Qwen3-0.6B ([check_ane.log](check_ane.log)): passed in 81 s, most of it compiling. Placement: device `ane`, float16, 28 engine blocks, 0 GPU blocks, 2 forward and 2 backward rows, 4 retries.
- **`gpu_ane` preflight** ([check_gpu_ane.log](check_gpu_ane.log)): passed with 1 engine block and 27 GPU blocks.
- **`split` pair started together** ([check_split_gpu.log](check_split_gpu.log), [check_split_ane.log](check_split_ane.log), [check_split_memory.json](check_split_memory.json)):
  - Both preflights passed.
  - System-wide used memory, sampled each second, rose from 7.34 GiB to a peak of 14.45 GiB of 16 GiB, about +7.1 GiB. Swap grew by 0.8 GiB over 82 s.

## Limitations

- **Memory.** The memory figure is system-wide, with other applications open (editor, browser, assistant). The increase is the better estimate, and it is approximate, because macOS compression and file cache move "available" memory. Engine program memory may be attributed to the `aned` daemon rather than to the client processes. A preflight runs only 2 updates, so a sustained run may use more.
- **Other Macs and full runs.** Neither the M4 Air nor the M1 has run an engine mode. No federated `ane` or `split` run has been done. `split` on the M1 8 GB is unlikely to fit (inferred from the +7.1 GiB increase).
