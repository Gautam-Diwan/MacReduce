---
title: "MacReduce knowledge index"
type: index
status: active
updated: 2026-12-05
sources: []
---

# MacReduce knowledge index

MacReduce is a course project on Apple Silicon. As of [decision 0003](decisions/0003-build-target.md) the build target is a per-request phase-placement scheduler for LLM serving (drafter engine, speculation depth, prefix-KV source) plus the benchmark that tests it against the strongest static configuration. The earlier Wi-Fi local-SGD trainer is retained as a measured prototype, not the research claim. The earlier measured inventory is one M4 (macOS 26.5, MLX 0.32.4). On 2026-11-12 the team reported an M4 Air 24 GB, M4 Pro 16 GB, and M1 Air 8 GB. A [2026-11-24 GPU connectivity pilot](experiments/2026-11-24-three-mac-gpu-federation.md) completed three Flower/Tailscale rounds on those machines; it is not the three-epoch study. A [2026-11-28 packed int8 test](experiments/2026-11-28-three-mac-int8-federation.md) ran three rounds of eight local steps with per-client timing. A [2026-11-29 4,096-line run](experiments/2026-11-29-three-mac-4096-federation.md) completed 25 rounds × 32 steps with held-out evaluation (full test ppl 25.10); the M1 worker reports 2.26 GB peak MLX memory without checkpointing. A [2026-11-30 packed single-Mac control](experiments/2026-11-30-packed-local-4096.md) on the same prefix reached full test ppl **24.37** (equal steps). Token-matched 2,400 union steps reached test **25.80**; the Air shard alone reached **27.55** ([report](experiments/2026-11-30-packed-local-token-controls.md)). A [2026-12-05 five-client 12,288-line heterogeneous split](experiments/2026-12-05-five-client-split-12288.md) completed 80 rounds (GPU-eval test **26.54**, val **27.20**; subset best v10 **23.29**). `--heterogeneous` GPU (K 96/80/32) remains **unmeasured**. The calibrated recipe remains [proposed](research/three-mac-wireless-federation.md). A one-M4 Qwen2.5 depth sweep, warm prefix reload, and CPU draft trial are recorded in [state](project/state.md). The joint speed hypothesis was not met. The serving pin is now Qwen3, with a token check rather than a new sweep. A Qwen3 depth sweep is recorded beside the Qwen2.5 study. A convolution under `CPU_AND_NE` produced several consecutive mactop samples of Neural Engine power and bandwidth, while `CPU_ONLY` stayed at zero. A later decoder run placed attention on the Neural Engine for two mactop samples; the three-sample gate left that time out of the ranking. A 28-layer forward at the Qwen3-0.6B widths ran once on the Neural Engine, and saving the package failed because the disk is full. In that earlier measurement, the pinned Qwen3 weights were not converted and no second Mac participated. Decision 0003 now allows a private-API ANE stack when it addresses an open gap, and the training baseline is QLoRA of Qwen3-0.6B on WikiText-2. The 10-805 proposal, lead Gautam Diwan (gdiwan), is heterogeneous federated learning under the name MacReduce. A client is a GPU, a combined GPU and Neural Engine, or those devices as two clients, and every Mac repeats that choice. The payload is a LoRA adapter delta. The curve is three epochs on the first 4,096 WikiText-2 training lines. The Flower remote-worker path is in the [Tailscale runbook](guides/tailscale-federation.md). A physical three-Mac GPU pilot is recorded; `--data-size 12288` GPU uniform / GPU `--heterogeneous` is unrun. Split-5 12288 `--heterogeneous` is measured (test 26.54). The 4,096-line packed three-epoch GPU run is measured. Three-Mac `gpu_ane` is measured (test 28.17). A [six-client split](experiments/2026-12-01-six-client-split-stall.md) stalled at 5/6: M1 ANE never initialized under system pressure on 8 GB, which is why default split is five clients. [Five-client split](experiments/2026-12-01-five-client-split-4096.md) completed 25×32 (GPU-eval test **26.04** vs GPU FedAvg 25.10 and gpu_ane 28.17). [Three-Mac `--mode ane`](experiments/2026-12-03-three-mac-ane-4096.md) completed 25×32 (GPU-eval test **27.40**; M1 train loss stayed ~10). Serving stays as future scope.

**Start with [decision 0003](decisions/0003-build-target.md), then [current state](project/state.md), [the dated roadmap](project/roadmap.md), and [research candidates](research/novelty.md).** For the proposal, read [the active project proposal](../docs/proposal.md). For runnable commands, use [the project README](../README.md).

This wiki contains maintained synthesis, not a claim that every linked source has been fully read. Source cards state reading scope. Follow [the maintenance workflow](how-to-use.md) when adding or changing knowledge.

## Start here

- [Using and maintaining the MacReduce wiki](how-to-use.md)
- [Current implementation and evidence](project/state.md)
- [Implementation order and completion gates](project/roadmap.md)
- [Training architecture and extension points](project/architecture.md)
- [Wiki schema and evidence rules](schema.md)
- [MacReduce wiki change log](log.md)
- [M4 Pro 16 GB GPU and GPU+ANE baseline report](../evidence/M4_16GB/README.md)
- [One-Mac feasibility probe, 2026-10-28](experiments/2026-10-28-one-mac-feasibility.md)
- [Packed single-Mac 4,096-line control, 800 steps, 2026-11-30](experiments/2026-11-30-packed-local-4096.md)
- [Packed single-Mac ANE 4,096-line control, 800 steps, GPU eval, 2026-11-30](experiments/2026-11-30-packed-local-ane-4096.md)
- [Packed single-Mac token-matched controls, 2026-11-30](experiments/2026-11-30-packed-local-token-controls.md)
- [Three-Mac packed int8 GPU federation, 4,096 lines, 25 rounds, 2026-11-29](experiments/2026-11-29-three-mac-4096-federation.md)
- [Three-Mac packed int8 GPU+ANE federation, 4,096 lines, 25 rounds, 2026-11-30](experiments/2026-11-30-three-mac-gpu-ane-4096.md)
- [Six-client split stall: M1 ANE never initialized, 2026-12-01](experiments/2026-12-01-six-client-split-stall.md)
- [Five-client packed int8 split federation, 4,096 lines, 25 rounds, 2026-12-01](experiments/2026-12-01-five-client-split-4096.md)
- [Three-Mac packed int8 ANE-only federation, 4,096 lines, 25 rounds, 2026-12-03](experiments/2026-12-03-three-mac-ane-4096.md)
- [Five-client packed int8 split federation, 12,288 lines, 80 rounds, heterogeneous K, 2026-12-05](experiments/2026-12-05-five-client-split-12288.md)
- [Three-Mac packed int8 GPU federation systems test, 2026-11-28](experiments/2026-11-28-three-mac-int8-federation.md)
- [Three-Mac GPU Flower/Tailscale connectivity pilot, 2026-11-24](experiments/2026-11-24-three-mac-gpu-federation.md)
- [All 28 Qwen3 blocks on the Neural Engine: backprop correctness, 2026-11-30](experiments/2026-11-30-ane-only-backprop.md)

- [M1 Air int8 worker records, 2026-11-28](../evidence/tailscale-federation-2026-11-28-m1-int8/README.md) — worker receipts and earlier failure excerpts; coordinator commits unverified.

## Implementation guides

- [Validate the MLX path on the M4](guides/mlx-validation.md)
- [Run three-Mac federation over Tailscale with Flower](guides/tailscale-federation.md)
- [Run and characterize a physical WiFi cluster](guides/wifi.md)
- [Move beyond the synthetic Transformer](guides/model-scaling.md)
- [Schedule unequal Macs without hiding objective changes](guides/heterogeneity.md)
- [Integrate ANE training through falsifiable gates](guides/ane.md)
- [Write an ANEForge program](guides/aneforge.md)
- [ANEForge lookup](queries/aneforge.md)
- [Make profiling useful for scientific claims](guides/profiling.md)
- [CPU matrix units M5 GPU paths and other resources](guides/accelerators.md)
- [Run one larger model across Macs as a separate path](guides/inference.md)
- [Scale transport and preserve recovery semantics](guides/transport.md)
- [Optimizer state DiLoCo and adapter aggregation](guides/optimizers-adapters.md)

## Research

- [Three-Mac wireless federation: comparable recipe and networking (AWS background)](research/three-mac-wireless-federation.md)
- [Training optimization strategy for federated QLoRA](research/training-optimization-strategy.md)
- [Heterogeneous local steps for the three-Mac run (implemented, unmeasured)](research/heterogeneous-local-steps.md)
- [Heterogeneous local steps for five-client split (12288 measured)](research/heterogeneous-split-five.md)

- [Related work and limits on novelty](research/related-work.md)
- [Research contribution candidates and falsification plans](research/novelty.md)
- [Evaluation plan and acceptance gates](research/experiments.md)
- [Unknowns contradictions and next literature searches](research/gaps.md)
- [ANEForge URL index](research/aneforge-url-index.md)

## Decisions

- [Decision 0003 Build a phase-placement scheduler and benchmark, not a fabric](decisions/0003-build-target.md)
- [Decision 0004 Federated run configuration: 32 local steps, data presets, MLflow](decisions/0004-federated-run-configuration.md)
- [Decision 0005 ANE-only placement: decoder blocks on the Neural Engine, the rest on the GPU](decisions/0005-ane-only-placement.md)
- [Decision 0006 Three-Mac GPU+ANE and split federation](decisions/0006-three-mac-gpu-ane-and-split.md)
- [Decision 0002 Preserve measurement and objective semantics](decisions/0002-measurements.md)
- [Decision 0001 Trainer first over Wi-Fi (superseded)](decisions/0001-scope.md)

## Templates

- [Experiment report template](templates/experiment.md)
- [Source synthesis template](templates/source.md)
- [Decision record template](templates/decision.md)

## Sources
- [S01 — Karpathy LLM Wiki](sources/S01.md)
- [S02 — MLX distributed communication](sources/S02.md)
- [S03 — AirTrain](sources/S03.md)
- [S04 — DiLoCo](sources/S04.md)
- [S05 — Streaming DiLoCo](sources/S05.md)
- [S06 — FedNova](sources/S06.md)
- [S07 — AdaComm](sources/S07.md)
- [S08 — HEW Local SGD](sources/S08.md)
- [S09 — FusionML CPU GPU coexecution](sources/S09.md)
- [S10 — ANEForge training](sources/S10.md)
- [S11 — maderix ANE training](sources/S11.md)
- [S12 — Orion](sources/S12.md)
- [S13 — M5 GPU neural accelerators](sources/S13.md)
- [S14 — Apple XNU SME](sources/S14.md)
- [S15 — MLX Metal capture](sources/S15.md)
- [S16 — Core ML profiling](sources/S16.md)
- [S17 — mactop](sources/S17.md)
- [S18 — EXO](sources/S18.md)
- [S19 — MLX LM LoRA](sources/S19.md)
- [S20 — FedAvg](sources/S20.md)
- [S21 — Apple M1 announcement](sources/S21.md)
- [S22 — Hello SME](sources/S22.md)
- [S23 — maderix ANE repository README](sources/S23.md)
- [S24 — Hypura storage-tier scheduler](sources/S24.md)
- [S25 — AtomGradient hybrid ANE MLX bench](sources/S25.md)
- [S26 — eejd rs-ane-infer](sources/S26.md)
- [S27 — ANE Fieldfare](sources/S27.md)
- [S28 — RavenX distributed LoRA on MLX JACCL](sources/S28.md)
- [S29 — laya-apple GPU plus ANE routing](sources/S29.md)
- [S30 — DGX Spark Mac Studio prefill decode disaggregation](sources/S30.md)
- [S31 — Mac Spark playbook RDMA prefill handoff](sources/S31.md)
- [S32 — MLX LM generate speculative decoding source](sources/S32.md)
- [S33 — MLX LM speculative decoding issue search](sources/S33.md)
- [S34 — MLX tensor parallelism example](sources/S34.md)
- [S35 — MLX data parallelism example](sources/S35.md)
- [S36 — coremltools compute units](sources/S36.md)

- [S37 — Apple Neural Engine: Architecture, Programming, and Performance](sources/S37.md)

- [S158 — ANEForge examples README](sources/S158.md)

- [S159 — ANEForge on-device training demo](sources/S159.md)

- [S160 — ANEForge resident state demo](sources/S160.md)

- [S161 — ANEForge causal LLaMA block example](sources/S161.md)
- [S38 — ANEForge: Python for direct computation on the Apple Neural Engine](sources/S38.md)
- [S39 — arXiv abstract 2606.17090 ANEForge](sources/S39.md)
- [S40 — ANEForge homepage](sources/S40.md)
- [S41 — ANEForge main branch file tree](sources/S41.md)
- [S42 — ANEForge docs ANEForge](sources/S42.md)
- [S43 — ANEForge docs API reference](sources/S43.md)
- [S44 — ANEForge docs Overview](sources/S44.md)
- [S45 — ANEForge docs Compile, optimize, estimate](sources/S45.md)
- [S46 — ANEForge docs Graph & operators](sources/S46.md)
- [S47 — ANEForge docs Applied math](sources/S47.md)
- [S48 — ANEForge docs Pretrained models](sources/S48.md)
- [S49 — ANEForge docs Training & autograd](sources/S49.md)
- [S50 — ANEForge docs Capabilities](sources/S50.md)
- [S51 — ANEForge docs Cross-chip deployment](sources/S51.md)
- [S52 — ANEForge docs Autograd internals](sources/S52.md)
- [S53 — ANEForge docs Native bridges](sources/S53.md)
- [S54 — ANEForge docs Capabilities & targets](sources/S54.md)
- [S55 — ANEForge docs Compile pipeline](sources/S55.md)
- [S56 — ANEForge docs Model loaders](sources/S56.md)
- [S57 — ANEForge docs Numerics](sources/S57.md)
- [S58 — ANEForge docs Op quirks](sources/S58.md)
- [S59 — ANEForge docs Optimizer & cost model](sources/S59.md)
- [S60 — ANEForge docs Overview](sources/S60.md)
- [S61 — ANEForge docs Development](sources/S61.md)
- [S62 — ANEForge docs Dispatch backends](sources/S62.md)
- [S63 — ANEForge docs e5rt dispatch reference](sources/S63.md)
- [S64 — ANEForge docs FAQ](sources/S64.md)
- [S65 — ANEForge docs Getting started](sources/S65.md)
- [S66 — ANEForge docs Glossary](sources/S66.md)
- [S67 — ANEForge docs LLMs (decode, MoE, speculative)](sources/S67.md)
- [S68 — ANEForge docs MIL primer](sources/S68.md)
- [S69 — ANEForge docs MLPerf (ResNet-50 on the ANE)](sources/S69.md)
- [S70 — ANEForge docs Numeric correctness cliffs](sources/S70.md)
- [S71 — ANEForge docs ONNX import](sources/S71.md)
- [S72 — ANEForge docs Op catalog](sources/S72.md)
- [S73 — ANEForge docs Reproducibility](sources/S73.md)
- [S74 — ANEForge docs Roadmap](sources/S74.md)
- [S75 — ANEForge docs Hardware results (ANE leaderboard)](sources/S75.md)
- [S76 — ANEForge docs Training on the ANE](sources/S76.md)
- [S77 — ANE guide Introduction](sources/S77.md)
- [S78 — ANE guide Appendix A. Operation-by-device matrix](sources/S78.md)
- [S79 — ANE guide Appendix B. Hidden-layer catalog](sources/S79.md)
- [S80 — ANE guide Appendix C. Decoded reference tables](sources/S80.md)
- [S81 — ANE guide Appendix D. Glossary](sources/S81.md)
- [S82 — ANE guide Appendix E. Provenance](sources/S82.md)
- [S83 — ANE guide Methodology](sources/S83.md)
- [S84 — ANE guide Open questions](sources/S84.md)
- [S85 — ANE guide Revision history](sources/S85.md)
- [S86 — ANE guide Statements](sources/S86.md)
- [S87 — ANE guide Introduction](sources/S87.md)
- [S88 — ANE guide 1. What the ANE is](sources/S88.md)
- [S89 — ANE guide 2. Execution model](sources/S89.md)
- [S90 — ANE guide 3. Numerics](sources/S90.md)
- [S91 — ANE guide 4. Capability surface](sources/S91.md)
- [S92 — ANE guide 5. Software stack](sources/S92.md)
- [S93 — ANE guide 6. Dispatching without Core ML](sources/S93.md)
- [S94 — ANE guide 7. Weights and compression](sources/S94.md)
- [S95 — ANE guide 8. Entitlement boundary](sources/S95.md)
- [S96 — ANE guide 9. Roofline](sources/S96.md)
- [S97 — ANE guide 10. Power and efficiency](sources/S97.md)
- [S98 — ANE guide 11. ANE, GPU, and CPU](sources/S98.md)
- [S99 — ANE guide 12. Across the chip family](sources/S99.md)
- [S100 — ANE guide 13. Vision, convolution, and encoders](sources/S100.md)
- [S101 — ANE guide 14. LLM case study](sources/S101.md)
- [S102 — ANE guide 15. Training on the engine](sources/S102.md)
- [S103 — ANE guide 16. Numerical and scientific computing](sources/S103.md)
- [S104 — ANE guide 17. Model-design rules](sources/S104.md)
- [S105 — ANE guide 18. Optimization and the cost model](sources/S105.md)
- [S106 — ANE guide 19. Pitfalls and limits](sources/S106.md)
- [S107 — ANE guide Interlude. Below the API: how the engine works](sources/S107.md)
- [S108 — ANE guide 20. Datapath and MAC geometry](sources/S108.md)
- [S109 — ANE guide 21. Memory hierarchy](sources/S109.md)
- [S110 — ANE guide 22. Compiler](sources/S110.md)
- [S111 — ANE guide 23. Program and container format](sources/S111.md)
- [S112 — ANE guide 24. HAL and capability gates](sources/S112.md)
- [S113 — ANE guide 25. Compression internals](sources/S113.md)
- [S114 — ANE guide 26. Hidden layers and direct netplist authoring](sources/S114.md)
- [S115 — ANE guide 27. Kernel driver and IOKit ABI](sources/S115.md)
- [S116 — ANE guide 28. Address translation and the DART](sources/S116.md)
- [S117 — ANE guide 29. Firmware](sources/S117.md)
- [S118 — ANE guide 30. Host-to-firmware command protocol](sources/S118.md)
- [S119 — ANE guide 31. Power and thermal](sources/S119.md)
- [S120 — ANE guide 32. Security and isolation](sources/S120.md)
- [S121 — ANE guide 33. Telemetry and hardware counters](sources/S121.md)
- [S122 — ANE guide 34. Cross-silicon targets](sources/S122.md)
- [S123 — ANE guide 35. Per-family code generation](sources/S123.md)
- [S124 — ANE guide 36. Predicted upper tier](sources/S124.md)
- [S125 — ANE guide References](sources/S125.md)

- [S162 — FedAvg publisher paper](sources/S162.md)

- [S163 — FedNova publisher paper](sources/S163.md)

- [S164 — FLoRA v1 aggregation method](sources/S164.md)

- [S165 — FedEx-LoRA v4 exact aggregation](sources/S165.md)

- [S166 — Tailscale connection types](sources/S166.md)

- [S167 — Tailscale pricing November 2026](sources/S167.md)

- [S168 — Tailscale Peer Relays](sources/S168.md)

- [S169 — AWS EC2 Mac instances November 2026](sources/S169.md)

- [S170 — AWS Mac Dedicated Host price extract Virginia](sources/S170.md)

- [S171 — AWS Lightsail pricing November 2026](sources/S171.md)

- [S172 — AWS EC2 transfer pricing November 2026](sources/S172.md)

- [S173 — AWS VPC IPv4 and NAT pricing](sources/S173.md)

- [S174 — AWS EBS pricing](sources/S174.md)

- [S175 — MLX LM v0.32.2 LoRA documentation](sources/S175.md)

- [S176 — MLX 0.32.4 distributed communication](sources/S176.md)

- [S177 — Flower deployment runtime November 2026](sources/S177.md)

- [S178 — Flower TLS deployment November 2026](sources/S178.md)

- [S179 — Apple M1 MacBook Air specifications](sources/S179.md)

- [S180 — OpenSSH port forwarding manual](sources/S180.md)

- [S181 — Tailscale CLI command reference](sources/S181.md)

- [S182 — Flower 1.43.0 published package metadata](sources/S182.md)

- [S183 — Flower 1.43.0 transport and lifecycle source excerpts](sources/S183.md)

- [S184 — DiLoCo v3 full text](sources/S184.md)

- [S185 — Streaming DiLoCo v1 full text](sources/S185.md)

- [S186 — FFA-LoRA v1 full text](sources/S186.md)
- [S187 — FedProx v5 full text](sources/S187.md)
- [S188 — SCAFFOLD v4 full text](sources/S188.md)
- [S189 — Asynchronous Local-SGD for language modeling v2 full text](sources/S189.md)
- [S190 — HALoS v1 full text](sources/S190.md)

- [S187 — FedProx v5 full text](sources/S187.md)

- [S188 — SCAFFOLD v4 full text](sources/S188.md)

- [S189 — Asynchronous Local-SGD for language modeling v2 full text](sources/S189.md)

- [S190 — HALoS v1 full text](sources/S190.md)
