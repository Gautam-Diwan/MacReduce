# Local validation evidence

Later records live beside this October 22 inventory. The packed single-Mac 4,096-line 800-step control is [packed-local-4096-2026-11-30](packed-local-4096-2026-11-30/README.md). Token-matched union 2,400 steps: [packed-local-4096-tokens-2026-11-30](packed-local-4096-tokens-2026-11-30/README.md). Air one-shard: [packed-local-4096-air-shard-2026-11-30](packed-local-4096-air-shard-2026-11-30/README.md). The 4,096-line three-Mac packed int8 GPU run is [federation-4096-2026-11-29](federation-4096-2026-11-29/README.md). The six-client split stall (M1 ANE never initialized) is [federation-split-2026-12-01](federation-split-2026-12-01/README.md). The five-client 25-round split (test 26.04) is [federation-split-5-2026-12-01](federation-split-5-2026-12-01/README.md). The five-client 12,288-line heterogeneous split (test 26.54) is [federation-split-5-12288-2026-12-05](federation-split-5-12288-2026-12-05/README.md). The three-Mac ANE-only 25-round run (test 27.40) is [federation-ane-2026-12-03](federation-ane-2026-12-03/README.md). The physical three-Mac GPU Flower/Tailscale pilot is [tailscale-federation-2026-11-24](tailscale-federation-2026-11-24/README.md). The earlier one-Mac loopback/preflight suite is [tailscale-federation-2026-11-12](tailscale-federation-2026-11-12/README.md). Offline step-cost and delta-codec measurements for the optimization plan are [training-optimization-2026-11-27](training-optimization-2026-11-27/README.md).

Collected October 22, 2026 on an Apple M4 MacBook Air, 24 GiB RAM, macOS 26.5, Python 3.12.12. The source package includes exact dependency versions in `requirements-tested.txt`.

| Check | Observed result |
|---|---|
| Automated suite | **20 passed, 1 skipped.** The skipped check explicitly requires Metal hardware access. |
| End-to-end reference run | Two separate worker processes, real HTTP over loopback, one physical Mac. |
| Model | 29,888-parameter causal byte Transformer; float32; 32-token sequences. |
| Training | Eight rounds, ten local SGD steps per worker per round, batches 2 and 4, learning rate 0.05. |
| Processed tokens | 15,360 committed training tokens. |
| Validation loss | **6.058714 → 1.768063**, fixed synthetic validation windows. |
| Checkpoint payload | 123,204 bytes per model snapshot. |
| CPU operator profiling | Trace contains 1,484 total events and 97 distinct CPU-operator names/categories, including matrix multiplication and backward operations. |
| Accelerate probe | 512×512 float32 SGEMM, three warmups, ten measurements; sampled numerical check passed. Internal matrix-unit dispatch remains unverified. |
| MLX GPU smoke test | Import failed because this sandbox cannot access a Metal device. |
| mactop | v2.1.5 installed; collection failed because the sandbox denied CPU feature queries. No power readings were obtained. |
| Instruments tooling | `xctrace` was unavailable in the installed developer tools. |

The reference run's elapsed duration is recorded in `reference-run/result.json`. It includes worker startup and polling but begins after coordinator initialization. It is not a Wi-Fi benchmark, sustained throughput measurement, or cluster speedup result. Both workers contend for the same physical CPU and memory. The small model is intentionally a transport and learning smoke test.

## Files

- [Reference run report](reference-run/report.md): phase durations, local training rates, transfer totals, and validation history.
- [Run result](reference-run/result.json): completion, losses, settings, and explicit untested fields.
- [Committed state](reference-run/state.json): model configuration, dataset fingerprint, receipts, checkpoint name and checksum.
- `reference-run/events/`: original coordinator and worker JSONL measurements.
- `reference-run/*.trace.json`: per-node application timelines. Each node has its own time origin.
- [CPU operator trace](cpu-operators.trace.json): one post-warmup step from a separate two-round instrumented demo, not the reference performance run.
- [Hardware inventory](hardware.json): detected M4 identity and unavailable probes, with reasons.
- [Accelerate result](accelerate.json): raw short-probe timing and correctness result.
- [mactop collection status](mactop/mactop.status.json): failure reason, version, and attempted command.
- [Test output](tests.txt): final suite result, including the optional hardware test skip.
- [Dependency versions](versions.json): installed package versions.

The tests cover unequal-token averaging, a one-step pooled-SGD numerical reference, causal attention, unsafe or malformed checkpoints, duplicate and conflicting updates, wrong run/version/token counts, checkpoint checksum failures, committed and uncommitted restart semantics, round deadlines, real HTTP authentication and size bounds, and a lost acknowledgement after an update has already been accepted.

The final HTTP tests and reference run passed after network permission was restored for local loopback connections. An earlier retry after resuming the task failed at socket binding because the previous turn's permission had expired; that was an environment restriction, not a training result.

Physical multi-Mac operation, Wi-Fi throughput, mixed CPU/MLX numerical parity, GPU capture, TLS connections, ANE training, and M5 neural-accelerator execution remain unverified. Missing measurements are not interpreted as zero utilization.
