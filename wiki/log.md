---
title: "MacReduce wiki change log"
type: log
status: active
updated: 2026-12-05
sources: ["S01"]
---

# MacReduce wiki change log

This log is append-only. Corrections get new entries rather than rewriting earlier decisions or results.

## 2026-10-22 — Project relocation and initial wiki

Moved the original prototype to the course project's `MacReduce` directory. Renamed the package, command, environment variables, and active documentation. Preserved original experiment bytes and archived proposal artifacts; the migration manifest records original hashes. The active proposal is Markdown under `docs/proposal.md`; archived Word documents retain historical branding.

Adopted Karpathy's local LLM-wiki pattern with immutable source snapshots, editable synthesis, an index, maintenance schema, and this log. Retrieved 22 sources; their UTC timestamps fall on October 23 because retrieval occurred after midnight UTC. Added implementation guides, evidence boundaries, staged experiments, decisions, source cards, and conditional novelty candidates.

The gist page/API, AirTrain main-branch path, and initial MLX-LM LoRA path needed fallback retrieval. See [the ledger](research/gaps.md). Paper reading scope is mostly abstract-only; this is an initial research map, not an exhaustive review. Structural lint and renamed-code validation are recorded in subsequent entries when completed.

## 2026-10-23 — Rename and wiki validation

The renamed package imports from the canonical course folder. The CPU test suite passes 25 tests with one intentionally skipped opt-in MLX test. A new two-worker loopback run completed eight rounds and reproduced the original validation loss (6.058714 to 1.768063). All 31 historical evidence-file checksums match the migration record. Raw source hashes and all 48 wiki pages passed structural lint. No physical Wi-Fi, multi-Mac, ANE, or M5 performance claim was added.

Added intake, search, and structural lint tools with tests for immutable source copying, duplicate rejection, provenance, path containment, and link/index integrity. Source URL mutability flags were conservatively corrected to true because these URLs do not guarantee immutable revisions; snapshot bytes and hashes were unchanged. Refined the active proposal with conditional research candidates and links to implementation gates. Paper reading remains mostly abstract-level; nearest-method full-paper review is unfinished.

## 2026-10-24 — MLX measurement, model config, and chunked artifacts

Measured the MLX GPU path on this M4: doctor smoke returned 4096.0, the opt-in parity test passed for the default model and a 2-layer config, and a 3-round loopback demo finished. `xctrace` was unavailable, so there is no GPU capture. The extended gradient audit and 100-step check were not run. Raw outputs are in [evidence/mlx-validation](../evidence/mlx-validation/README.md).

Added an immutable `ModelConfig` and repeated Transformer blocks. The default configuration still matches the original 29,888-parameter checkpoint bytes. Checkpoints and run state carry the config. Replaced the 2 MB response ceiling with a 64 MiB chunked artifact protocol: manifest, chunk hashes, size check before allocation, temp file, and atomic complete only after hashes match. Duplicate retries do not apply an update twice. Partial and corrupt uploads are rejected. Compression, a real corpus, a 1M-parameter model, and physical Wi-Fi remain undone.

The default suite passed 33 tests with 2 opt-in MLX tests skipped. Those two tests passed when enabled. `ruff check .` passed. This entry records that structural review; it does not claim the unfinished MLX or scaling gates.

## 2026-10-25T04:12:57.015352+00:00 — Intake S23

Added [S23](sources/S23.md) as unread; source synthesis is pending.

## 2026-10-25T04:12:57.042026+00:00 — Intake S24

Added [S24](sources/S24.md) as unread; source synthesis is pending.

## 2026-10-25T04:12:57.064272+00:00 — Intake S25

Added [S25](sources/S25.md) as unread; source synthesis is pending.

## 2026-10-25T04:12:57.085979+00:00 — Intake S26

Added [S26](sources/S26.md) as unread; source synthesis is pending.

## 2026-10-25T04:12:57.107538+00:00 — Intake S27

Added [S27](sources/S27.md) as unread; source synthesis is pending.

## 2026-10-25T04:12:57.129013+00:00 — Intake S28

Added [S28](sources/S28.md) as unread; source synthesis is pending.

## 2026-10-25T04:12:57.152461+00:00 — Intake S29

Added [S29](sources/S29.md) as unread; source synthesis is pending.

## 2026-10-25T04:12:57.174762+00:00 — Intake S30

Added [S30](sources/S30.md) as unread; source synthesis is pending.

## 2026-10-25T04:12:57.197710+00:00 — Intake S31

Added [S31](sources/S31.md) as unread; source synthesis is pending.

## 2026-10-25T04:12:57.220448+00:00 — Intake S32

Added [S32](sources/S32.md) as unread; source synthesis is pending.

## 2026-10-25T04:12:57.243483+00:00 — Intake S33

Added [S33](sources/S33.md) as unread; source synthesis is pending.

## 2026-10-25T04:12:57.267871+00:00 — Intake S34

Added [S34](sources/S34.md) as unread; source synthesis is pending.

## 2026-10-25T04:12:57.290438+00:00 — Intake S35

Added [S35](sources/S35.md) as unread; source synthesis is pending.

## 2026-10-25T04:12:57.312833+00:00 — Intake S36

Added [S36](sources/S36.md) as unread; source synthesis is pending.

## 2026-10-25 — Scope correction, source refresh, and decision 0003

The user rejected the Wi-Fi local-SGD framing. Fetched and read primary READMEs and docs for the systems named as prior art and intook them as S23–S36 (one intake each, entries above): maderix/ANE top README (S23, contains the GPU-prefill to ANE-decode IOSurface claim that S11 does not), Hypura (S24), AtomGradient hybrid ANE/MLX bench (S25), rs-ane-infer (S26), ANE Fieldfare (S27), RavenX distributed LoRA over JACCL (S28), laya-apple (S29), BTankut DGX Spark plus Mac Studio P/D over ZeroMQ (S30, resolved by repository search), Mac Spark playbook (S31), `mlx_lm/generate.py` speculative path (S32, read not run), an mlx-lm issue search with four issue bodies read (S33), MLX tensor- and data-parallel example pages (S34, S35), and the coremltools compute-units section (S36). Each source card states inspected scope, findings, limitations, and the claim it blocks. All numbers are source-reported; none were reproduced.

Re-read S02 and S18 without changing bytes. The uploaded `distributed-0.html` is a text rendering of the same MLX 0.32.4 page as S02 and was not intaken. The EXO README on `main` was byte-identical to S18; API metadata shows the repository active and not archived. Retrieval failures recorded in the gaps ledger: two guessed MLX example URLs (404, corrected from S02 link targets), `pipeline_generate.py` (404), and Apple Developer pages that return a JavaScript shell.

Wrote [decision 0003](decisions/0003-build-target.md): build a per-request phase-placement scheduler for LLM serving (drafter engine, speculation depth, prefix-KV source) plus an A-B-B-A benchmark against the strongest static configuration, on the available M4, with a second Mac only for the remote prefix arm. Marked decision 0001 superseded. Rewrote [novelty](research/novelty.md) with the Wi-Fi study demoted and the reasons; rewrote [related work](research/related-work.md), [gaps](research/gaps.md), [roadmap](project/roadmap.md), and [state](project/state.md); added scope notes to the Wi-Fi, inference, ANE, experiments, and architecture pages; updated the index. No scheduler code was written and no new measurement was taken; the trainer remains the measured prototype. Structural lint passed with 63 pages and 36 sources. Literature searches on adaptive speculation depth and KV reuse policies are still owed before any novelty wording.

## 2026-10-25 — Placement scheduler code

Added a tested placement rule and an A-B-B-A harness. The rule chooses drafter engine, depth in {0, 1, 2, 4, 8}, and prefix source from measured costs. An unverified ANE cost cannot win. A missing link rate is not treated as a free transfer. `macreduce equivalence` then ran on this M4 with `mlx-lm==0.32.2` and `mlx==0.32.4`. Greedy speculative decoding at depth 2 matched greedy decoding for 16 tokens on the short, long, and code prompts. All three hit the token cap. That is not a timing result or a depth sweep. Record: [evidence/serve-equivalence](../evidence/serve-equivalence/README.md). CPU and ANE drafters have no executor. The local-SGD trainer is unchanged.

## 2026-10-25 — One-M4 placement study

Ran `macreduce bench` with three fresh-process cycles, 32 tokens, and the pinned Qwen2.5 1.5B/0.5B 4-bit pair. All 45 depth trials matched greedy tokens and all hit the length cap. Short prompts were fastest with no draft. Long prompts decoded fastest at depth 4 (about 137 tok/s versus about 96 with no draft) and reached the first token fastest with no draft. Code decoded fastest at depth 2; the cost model chose depth 4 and was slower on the held-out passes. A CPU-loaded draft matched the short prompt and was slower than no draft. Reloading a just-written prefix cache matched recomputed tokens; that load time is a warm page cache, not cold storage or a network. `coremltools` is absent, so the ANE gate did not run. No second Mac was available. Per-step depth changes were not implemented. Record: [evidence/serve-benchmark](../evidence/serve-benchmark/README.md).

## 2026-10-25 — Qwen3 pin and Core ML plan probe

Replaced the serving pin. Qwen2.5 evidence was left in place. Gemma 4 E4B and E2B 4-bit are about 8.8 GB together; `df` showed 3.0 GiB free on this volume, so they were not downloaded. Qwen3.5 was not pinned: the installed `mlx-lm` 0.32.2 `qwen3_5.py` `make_cache` uses `ArraysCache` for linear-attention layers, and that cache reports `is_trimmable()` false, which stock speculative decoding rejects. Qwen3 has no `make_cache`, so generation builds a `KVCache`, which is trimmable.

Pinned `mlx-community/Qwen3-1.7B-4bit` at `3b1b1768f8f8cf8351c712464f906e86c2b8269e` and `mlx-community/Qwen3-0.6B-4bit` at `73e3e38d981303bc594367cd910ea6eb48349da8`, both last modified 2025-04-28. The loader now passes those revisions. On this M4, greedy speculative decoding at depths 1, 2, and 4 matched greedy decoding for 32 tokens on short, long, and code. Depth 8 matched long and code and mismatched the short prompt at token 26. No new speed sweep was run. Record: [evidence/serve-equivalence-qwen3](../evidence/serve-equivalence-qwen3/README.md).

Installed `coremltools==9.0` into the serve extra. `macreduce ane` converts a float16 3-to-64 convolution and reads `MLComputePlan` for `CPU_AND_NE` and `CPU_ONLY`. The plan assigns the convolution and ReLU to `MLNeuralEngineComputeDevice` under the first constraint and to `MLCPUComputeDevice` under the second. Twenty predictions took about 0.038 s either way, so wall time does not confirm residency. `powermetrics` refused without superuser, and ANE watts stay null. The draft model was not converted, so `placement_verified` stays false. coremltools says Torch 2.7.0 is the newest version it has tested; this environment has Torch 2.14.1 and the conversion still produced an mlprogram. Record: [evidence/ane-probe](../evidence/ane-probe/README.md).

## 2026-10-25 — Gemma 4 pair and mactop during the convolution

The Hugging Face cache directories for `mlx-community/gemma-4-e4b-it-4bit` and `mlx-community/gemma-4-E4B-it-assistant-bf16` contained the README only. The weights were downloaded at `475b9088d29754a3379866cf5aeb6b41acd313c2` and `844e008e06ef5562bdb89428d851d0634d119dcd`. `mlx-lm` 0.32.2 rejects the assistant with `Model type gemma4_assistant not supported.` The model card describes that file as a 4-layer MTP drafter for `mlx_vlm`, paired with the 15.91 GB bf16 E4B, which was not downloaded because 7.1 GiB remained free. `mlx_vlm` was not installed. The 4-bit target alone, on one raw 32-token prompt, decoded at 33.93 tok/s on the second pass. The same call on Qwen3 1.7B 4-bit decoded at 94.46 tok/s. The serving pin stays Qwen3. Record: [evidence/gemma4-local](../evidence/gemma4-local/README.md).

`macreduce ane` now also runs `mactop` v2.1.5, because `powermetrics` still requires superuser. On a repeat after the download finished, the first `CPU_AND_NE` sample reached 0.607 W and 4.81 GB/s of ANE bandwidth. The later samples in that 2-second window matched the idle floor. `CPU_ONLY` stayed at 0 W and 0 GB/s. `ane_active` stayed 0. The reading is system-wide. `placement_verified` stays false. Record: [evidence/ane-probe](../evidence/ane-probe/README.md).

## 2026-10-25 — Qwen3.5 2B speculative check, Gemma cache removed

Removed the Gemma 4 revisions downloaded for the previous check. The Hugging Face cache scan freed 5.371 GB: `gemma-4-e4b-it-4bit` at `475b9088d297` and `deb1db712068`, and `gemma-4-E4B-it-assistant-bf16` at `844e008e06ef`.

Loaded `mlx-community/Qwen3.5-2B-4bit` at `674aaa7240b91e8012fcad5d791b7dfe5ba90207` with draft `mlx-community/Qwen3.5-0.8B-4bit` at `da28692b5f139cb0ec58a356b437486b7dac7462`. The 2B cache is 18 `ArraysCache` layers and 6 `KVCache` layers. Plain generation ran. Speculative decoding raises `Speculative decoding requires a trimmable prompt cache (got {'ArraysCache'}).` The 4B repo `mlx-community/Qwen3.5-4B-4bit` at `0e7ffd5c629ef7719d4cbc04069232580bfa9d9c` was checked from its config: same `qwen3_5` class, 32 layers, `full_attention_interval` 4, so 24 linear layers. Its weights were not downloaded. The serving pin stays Qwen3. Record: [evidence/qwen35-local](../evidence/qwen35-local/README.md).

## 2026-10-25 — Qwen3 sweep and a multi-sample ANE record

`macreduce model-check` now loads the serving pair, records cache kinds when the model exposes `make_cache`, and writes one plain run plus one draft run. The short-prompt check on the Qwen3 pin matched at depth 2.

`macreduce bench --cycles 3 --max-tokens 32` then ran that pin. All 45 trials hit the length cap. Depths 0 through 4 matched greedy tokens. Depth 8 mismatched the short prompt at token 26 on every replicate, so those rates are absent. Exact depths decoded fastest at depth 2 on short (95 tok/s), long (99 tok/s), and code (95 tok/s). Time-to-first-token was fastest at depth 0 in every segment. The cost model did not beat hindsight on both metrics. A CPU draft on the short prompt matched and ran once. The warm prefix reload matched. Record: [evidence/serve-benchmark-qwen3](../evidence/serve-benchmark-qwen3/README.md).

`macreduce ane` was run again on a larger two-convolution network. The compute plan still assigns the convolutions and ReLUs to `MLNeuralEngineComputeDevice` under `CPU_AND_NE` and to `MLCPUComputeDevice` under `CPU_ONLY`. `mactop` v2.1.5 recorded nine consecutive samples at 0.581–0.802 W and 10.23–11.89 GB/s during the `CPU_AND_NE` loop (424 predictions in 8.00 s). The `CPU_ONLY` loop, 198 predictions in 8.04 s, stayed at 0 W and 0 GB/s for all 40 samples. Later samples in the `CPU_AND_NE` capture returned to the idle floor. `ane_active` stayed 0. `powermetrics` still requires superuser. The serving draft was not converted. Record: [evidence/ane-usage](../evidence/ane-usage/README.md).

## 2026-10-25 — Decoder block ranked across CPU, GPU, and the Neural Engine

`macreduce ane-workload` converts one float16 decoder block (batch 1, 128 tokens, width 256, four heads) and times it on CPU-only Core ML, CPU+Neural Engine, and PyTorch MPS. The compute plan assigns the linear and matmul ops to `MLNeuralEngineComputeDevice` under `CPU_AND_NE` and to `MLCPUComputeDevice` under `CPU_ONLY`. The largest absolute difference from the float32 PyTorch forward was 0.00307. Measured seconds per forward were 0.000168 on CPU, 0.000186 on the Neural Engine path, and 0.000666 on GPU. `choose_device` selected CPU. Three mactop samples during the Neural Engine loop read 1.54–14.22 GB/s; the CPU-only loop stayed at 0. Later samples in the Neural Engine capture returned to the idle floor. A concurrent GPU and Core ML run produced 13 overlapping samples. The Qwen draft weights were not converted, and ANEForge and Orion were not pinned: this is the Core ML inference path. Record: [evidence/ane-decoder](../evidence/ane-decoder/README.md).

## 2026-10-25 — Full-depth forward and the two-sample gate

A rerun of `macreduce ane-workload` measured the decoder at 0.000170 s on CPU+Neural Engine and 0.000176 s on CPU. mactop recorded two samples at 14.15 and 14.30 GB/s, then the capture returned to the idle floor. The gate required three samples, so `placement_verified` stayed false and the ranking omitted the Neural Engine time. The gate now accepts two samples. Record: [evidence/ane-decoder](../evidence/ane-decoder/README.md).

`macreduce infer` generated with the pinned Qwen3 pair on the short prompt. Plain decode was 83.0 tok/s. Speculative depth 2 was 92.7 tok/s and matched those tokens. A 28-layer network at the Qwen3-0.6B widths, 596,042,752 random parameters, compiled once with 1,213 Neural Engine ops and 0.0207 s per forward. The command could not save that package: the data volume is full, and the compiler copies the 1.1 GB weight file. The conversion now stops when less than 3 GB is free. Record: [evidence/infer-qwen3](../evidence/infer-qwen3/README.md).

## 2026-10-26 — Private ANE APIs allowed, WikiText-2 QLoRA baseline

Decision 0003 no longer bars private ANE APIs. An ANE training stack is in scope when it addresses a gap ANEForge, Orion, or maderix leave open. The training baseline is QLoRA of `mlx-community/Qwen3-0.6B-4bit` on Salesforce WikiText-2 raw v1, revision `b08601e04326c79dfdd32d625aee71d232d685c3`. The reusable module is `src/macreduce/train/finetune.py`, command `macreduce lora`. Perplexity is the exponential of the mean token loss, reported on the test split before and after the adapter.

## 2026-10-27 — Course proposal rewritten to one page

The open-ended proposal is [docs/proposal.md](../docs/proposal.md), with a one-page PDF beside it. Dataset: Salesforce WikiText-2 raw v1 at `b08601e04326c79dfdd32d625aee71d232d685c3`. Metric: full-split test perplexity. Baseline: one-epoch QLoRA of the pinned Qwen3-0.6B-4bit on the MLX GPU. The Neural Engine comparison is gated on residency and loss agreement. The October 23 Wi-Fi text is [archived](../docs/archive/proposal-2026-10-23.md). Course dates used here are feedback 2026-10-28, teams 2026-11-02, check-in 2026-11-18, and report 2026-12-01. The one-epoch perplexity and the training-step gate are not yet measured.

## 2026-10-27 — Distributed training and explicit Neural Engine stacks

The 10-805 proposal, lead Gautam Diwan (gdiwan), now asks three things on the same WikiText-2 QLoRA setup. Does an explicit ANEForge, Orion, or maderix training step beat the GPU baseline on perplexity or step time? Should the Neural Engine run inference while the GPU trains? Do a parameter server, local SGD, or a non-reducing inference seat beat ring all-reduce once a second Mac exists? `src/macreduce/train/plan.py` and `macreduce train-plan` write that list. The probe marks Orion and maderix unpinned. A missing import is not replaced with the GPU. No private stack was installed or run. Multi-Mac arms are unmeasured. The one-page proposal was rewritten to this question.

## 2026-10-27 — Heterogeneous all-reduce and a three-epoch curve

Search on this date, abstracts only, not ingested as source cards: BlueConnect decomposes all-reduce across a fast tier and a slow tier. Blink packs trees when link capacity is unequal. BytePS argues a flat all-reduce is no longer optimal once another device can sum gradients. MLX documents a TCP ring that is always available and a JACCL backend that needs Thunderbolt 5. This machine has neither a second Mac nor Thunderbolt 5.

The course plan now reports a single-Mac table and a multi-Mac table. The single-Mac baseline is GPU QLoRA. The single-Mac heterogeneous arm is a GPU rank plus an explicit Neural Engine rank in one reduction. The multi-Mac baseline is MLX ring all-reduce over GPU ranks. The other multi-Mac reductions are a flat heterogeneous all-reduce, a within-Mac sum followed by a ring, and a tree on four ranks. A mixed ring is rejected because a ring assumes equal ranks.

The fine-tuning curve is three epochs on the first 4,096 training lines, batch size 8, gradient accumulation 2. Validation and test stay the full WikiText-2 splits. The model stays the pinned Qwen3-0.6B-4bit. `macreduce lora` uses that schedule. The curve has not been run.

## 2026-10-27 — Heterogeneous federated learning

The course question is heterogeneous federated learning. The project name stays MacReduce. A client is a GPU, a GPU and Neural Engine combined, or those devices as two clients. Every Mac in a run uses the same mode and a shard of one WikiText-2 mixture. The payload is the LoRA adapter delta. FedAvg is the communication reduction. A per-step all-reduce is the control. Star, ring, and tree must match on uncompressed deltas. Unequal step counts use the FedNova normalization from S06, whose card is an abstract plus one equation, not a full-paper review. Int8 quantization keeps an error residual.

`src/macreduce/federation/federated.py` and `macreduce federate` implement the cohort, the shard, the averages, FedNova, and the quantizer. Tests cover those identities. No training run was started. No private stack was installed. FetchSGD and hierarchical quantized averaging were found by search on this date and are not source cards. Serving placement and speculative decoding remain in the tree as future scope. The one-page proposal was rewritten to this rubric. Multi-Mac cells are still unmeasured.

## 2026-10-27 — Federated round loop, still not trained

`run_federated` now runs FedAvg and per-step all-reduce on named adapter tensors, with int8 error feedback, FedNova, and star, ring, and tree means. A second Mac raises `PeerRequired` unless a relay is passed. The loopback relay was tested with synthetic payloads. It is not a second Mac. `src/macreduce/federation/lora_client.py` holds the MLX QLoRA local step and `require_ane`, which refuses a missing or uncompiled Neural Engine stack. `macreduce federate --execute` calls that path. It was not invoked. The CPU reference in the tests is SGD toward a fixed target, not WikiText. The proposal was rewritten in the shape of a one-page NeurIPS preprint, with WikiText-2, validation perplexity, and one-Mac GPU FedAvg named in the evaluation section. The official NeurIPS style file was not fetched. The PDF uses the same text width, Times text, abstract, and numbered sections.

## 2026-10-27 — ANEForge step on the engine

`aneforge==0.4.0` is installed in the project environment. `macreduce ane-forge` does `import aneforge as af`, runs four Adam steps of a 16-by-1 linear map, and keeps a 256-wide matmul busy. Forward, backward, and update use device mask `0x4`, the package's Neural Engine mask. During the matmul, system mactop showed Neural Engine power up to 0.79 W and combined bandwidth up to 2.9 GB/s. `ane_active` stayed 0. mactop is not per-process. Raw result: [evidence/ane-forge](../evidence/ane-forge/README.md). Orion still has no Python import. This is not a Qwen3 LoRA step.

## 2026-10-28T23:15:29.616023+00:00 — Intake S37

Added [S37](sources/S37.md) as unread; source synthesis is pending.

## 2026-10-28 — Read S37

Read the abstract, chapter 1 through the M1 envelope, the opening of chapter 6, chapter 14 sections 14.4 through 14.10, and chapter 15 of [S37](sources/S37.md). The PDF is 303 pages. The rest was not read. The card records the fp16 datapath, the direct `e5rt` route, and training by a host-built backward graph. Silicon figures in those chapters are the author's M1 and M5 measurements. [Related work](research/related-work.md) and the [ANE guide](guides/ane.md) link the card. This is not a claim about Qwen3 on the project M4.

## 2026-10-28 — One-Mac feasibility probe

`macreduce feasibility` ran three traces on this M4: GPU QLoRA, an ANEForge matmul, and both at once. MLX peak memory was about 1.3 GB under an 8 GB limit. GPU-only Neural Engine power was 0. The engine-only trace peaked at 0.76 W and 3.28 GB/s. One combined sample showed 15.9 W on the GPU and 0.73 W on the engine together. The engine graph is not Qwen3, so the arms do not share a perplexity or a delta. The 4-step, 2-batch perplexity is too short to be the proposal curve. Raw files: [evidence/feasibility](../evidence/feasibility/README.md). Report: [one-Mac feasibility](experiments/2026-10-28-one-mac-feasibility.md).

## 2026-10-28 — Curve figures

`macreduce lora` now traces mactop, including the Prometheus scrape, and writes matplotlib figures for loss, validation perplexity, power, cumulative energy, memory, and latency. `src/macreduce/observe/plots.py` and `src/macreduce/observe/telemetry.py` hold that code. `macreduce figures` redraws a saved run. Matplotlib and seaborn are project dependencies, added with uv. The three-epoch Qwen3-0.6B curve is the run those figures are for. The short feasibility probe is not that curve.

## 2026-10-28 — Working set, tqdm, checkpoints

The QLoRA entry is `python main.py --config configs/qlora_m4.yaml`. The memory budget is the GPU's recommended working set (`infrastructure.memory_limit_bytes: auto`), and the wired limit is raised to that size. An earlier search that capped MLX at 8 GB was stopped. `training.batch_size: auto` now keeps the microbatch with the highest steady tokens per second. The uncheckpointed step is tried first. Gradient checkpointing is only the fallback when that step does not fit. Accumulation is 1, so one microbatch is one AdamW update. The base stays Qwen3-0.6B 4-bit with rank-8 LoRA. The Qwen3 backward graph is still not compiled for the Neural Engine, so this step stays on the GPU. The training loop uses tqdm. Each epoch writes a checkpoint with the adapter, AdamW moments, and the step under `checkpoints/`. `--resume latest` continues that checkpoint. The three-epoch curve has not finished. The power figure is instantaneous watts, not cumulative joules.

## 2026-10-28 — Batch search starts small

A batch-16 step with no activation recomputation peaked at 19.08 GB, just over the 19.07 GB working set, at 171 tokens/s. That is the memory ceiling, not a fast step. The search now starts at batch 1 and stops when a larger batch drops below 90% of the best tokens/s. The running search was restarted so it uses that rule.

## 2026-10-28 — Curve started at batch 2

The search that this run used measured, with no activation recomputation: batch 1 at 285 tokens/s and 0.90 GB, batch 2 at 350 tokens/s and 2.92 GB, batch 4 at 220 tokens/s and 4.28 GB. It kept batch 2. An earlier pass the same evening ranked batch 1 above batch 2, so three probe steps are noisy. The live process is the second ranking. Baseline scoring of the full test split had started. The three-epoch result is not in yet. Checkpoints are every epoch.

## 2026-10-28 — Timestamped GPU and Neural Engine runs

The GPU-only curve was stopped during its baseline pass. Each `python main.py --config configs/qlora_m4.yaml` launch now creates a new directory under `evidence/qwen3-0.6b-curve/` named with the local timestamp, and figures are written only inside that directory. `placement.mode` is `gpu_ane`. The Qwen adapter still trains on the GPU. For the whole run a second thread keeps an ANEForge linear Adam step and two 512-by-2048 matmuls resident in one program, and the run stops if either program's device mask is not `0x4`. A 256-wide matmul on this machine is dispatch-floor bound at a predicted 63 us. The wider program compiled to `0x4` and a 20-call timing was 1.29 ms per call. That engine graph is not the Qwen adapter. The three-epoch result is not in yet.

## 2026-10-28 — LoRA branch on the Neural Engine

The side matmul is no longer the GPU+ANE training path. `placement.mode: gpu_ane` keeps the frozen 4-bit Qwen base on the GPU. The trainable product `(x @ A) @ B` and its gradients are ANEForge programs on device mask `0x4`. A mask other than `0x4` raises. On a 16-by-4-by-12 check, the engine gradients matched the MLX gradients at cosine 0.998 or better. `mx.compile` cannot call the engine, so that path runs the step without it. The launch log is `run.log` inside the timestamped run directory. The shared `run.log` is not the live log. The three-epoch result is not in yet.

## 2026-10-28 — Decoder block on the Neural Engine

The 20:45:53 launch died in the first training step with `AttributeError: 'Dropout' object has no attribute 'p'`. MLX stores the keep probability on `_p_1`. No training report was written. The rank-8 product path is not the GPU+ANE step anymore. Each such call is under the dispatch floor and it flushes the GPU graph.

`placement.mode: gpu_ane` now keeps blocks 0–26 as 4-bit QLoRA on the GPU. Block 27, the frozen base plus its LoRA, is one ANEForge program on device mask `0x4`. The host pads that program to sequence 512. Measured on this M4: one block at sequence 512 compiled in 2.8 s with no dispatch-floor warning, and a separate call timed the forward at 4.9 ms and the backward at 12.2 ms, with finite gradients. Two blocks produced a non-finite backward. Four blocks compiled a backward that failed to execute. Eight blocks failed in `ANECCompile`. A later one-step loss on random tokens was finite, and the LoRA gradients on block 26 (GPU) and block 27 (Neural Engine) were finite. A one-block toy matched the MLX block output at cosine above 0.98, and the output-projection gradient matched a finite difference within 25%. The devices alternate inside the step. The three-epoch result is not in yet.

## 2026-10-28 — Neural Engine backward loss scale

The 21:16 launch compiled block 27 and trained. Validation loss before any update was 4.191, perplexity 66.11. Train loss then rose from 4.56 at step 10 to 8.87 at step 50 and was NaN from step 60. The process was still stepping and was stopped around step 300. There was no traceback. The run directory is `evidence/qwen3-0.6b-curve/2026-10-28T21-16-00`.

On one WikiText batch the block forward matched MLX, loss 3.957 against 3.963. The language-model cotangent peaked near 1e-3. At that magnitude the fp16 backward for the query factor had cosine about -0.08 against the float32 gradient. Scaling the cotangent so its peak is 1, then dividing the gradients on the host, brought the hidden cotangent and every LoRA factor to cosine 1.000. A peak near 16 overflowed the same block. The host now applies that scale, and a non-finite training loss stops the run. The three-epoch result is not in yet.

## 2026-10-28 — Backward peak backs off

The 21:38 launch matched the GPU-only losses through step 60, where the window loss was 4.84. The next step raised `neural engine backward is not finite`. No checkpoint was written. Peak 1 overflows on that batch. The backward now retries cotangent peaks 0.25, 0.0625, and 0.015625, and records the first peak below 1. A 70-step replay with the same seed and batch 2 passed that step at peak 0.25. The step loss was 10.38, the next step was 3.62, and the mean of steps 63–70 was 4.14. The three-epoch result is not in yet.

## 2026-10-28 — Recipe, not the RMSNorm backward

The 22:12 launch died at step 111 with `neural engine cotangent is not finite`. A replay of that old recipe (LoRA scale 20, constant AdamW 1e-4, no clip) reproduced it. At the failing state the float32 block output was already 105984, past the fp16 maximum, so the engine forward returned inf and the head cotangent became NaN. Steps 91–100 of that launch included one 77 s step; replays of the same code did not repeat it.

An isolated aneforge `rms_norm` backward on a 512-by-1024 input with outliers of 4608 matched a float64 reference at cosine 1.00000. That overflow hypothesis is not what happened. On GPU-trajectory states, the block-27 backward at cotangent peak 1 was finite, with the hidden cotangent and every LoRA factor at cosine at least 0.9957 against float32. A float32 block 27, with no Neural Engine at all, diverged under the old recipe (10-step means 7.8–11 from step 120 to 200). The old recipe is the measured cause. The fp16 overflows were the consequence.

The training config now follows the published QLoRA and Qwen3 LoRA recipes: rank 8, mlx-lm scale 2.0, dropout 0, AdamW peak 1e-4, weight decay 0.01, 300 warmup steps from 1e-7, cosine decay to 1e-6, global gradient clip 1.0. Those values are read from `configs/qlora_m4.yaml`. Sources: mlx-lm discussion 1985, arXiv 2106.09685, arXiv 2305.14314, the Unsloth LoRA hyperparameter guide, and LLaMA-Factory `examples/train_lora/qwen3_lora_sft.yaml`. Scale 20 at 1e-4 was about ten times mlx-lm's own default pairing of scale 20 with 1e-5.

A 260-step GPU plus Neural Engine replay, seed 0, batch 2, real WikiText order, stayed finite. Ten-step means were 5.14, 4.11, 4.50, 4.62, 3.95, 3.98, 3.52, 3.70, 3.59, 3.45 at steps 10–100 and 3.08, 3.10, 3.23 at steps 200, 210, and 260. Step 61 was 3.87 and step 111 was 3.23. All 520 row-backwards used peak 1. Forward cosine against the GPU block stayed at least 0.99996. The hidden cotangent and every LoRA B factor stayed at cosine at least 0.9986. LoRA A cosines were low in the warmup (0 at steps 1–2, 0.40 at step 4) because B is still near zero and the A gradient is below fp16; the norm ratio on those factors was about 0.02–0.4, and the B gradients that actually move the adapter matched. The three-epoch result is not in yet.

## 2026-10-29T17:02:34.803510+00:00 — Intake S158

Added [S158](sources/S158.md) as unread; source synthesis is pending.

## 2026-10-29T17:02:34.826336+00:00 — Intake S159

Added [S159](sources/S159.md) as unread; source synthesis is pending.

## 2026-10-29T17:02:34.848237+00:00 — Intake S160

Added [S160](sources/S160.md) as unread; source synthesis is pending.

## 2026-10-29T17:02:34.870700+00:00 — Intake S161

Added [S161](sources/S161.md) as unread; source synthesis is pending.

## 2026-10-29 — ANEForge pages are searchable

The earlier crawl had saved S38–S157 as HTML and left them out of `raw/manifest.json`, so they were not sources and `wiki.py search` could not see them. S38–S125 are now registered. Each of those cards carries a short extract of the rendered page so a search hits the page that owns the term. The call rules are in [Write an ANEForge program](guides/aneforge.md) and the symptom table is in [ANEForge lookup](queries/aneforge.md).

S126–S157 were GitHub directory pages (fonts, badges, workflows, folder listings). They repeated the file tree in [S41](sources/S41.md) and were removed, notes and snapshots together. They had never been manifest records.

Four files from commit `896c4943c5ebf811c0e815f8d1381fd1e157fa7d` were read and saved: [S158](sources/S158.md), [S159](sources/S159.md), [S160](sources/S160.md), [S161](sources/S161.md). The paper PDF [S38](sources/S38.md) is still not text-extracted. The architecture-guide chapters were extracted into their cards and were not rewritten as call rules, except the sentences cited in the guide.

## 2026-11-12T18:26:46.854115+00:00 — Intake S162

Added [S162](sources/S162.md) as unread; source synthesis is pending.

## 2026-11-12T18:26:46.859173+00:00 — Intake S163

Added [S163](sources/S163.md) as unread; source synthesis is pending.

## 2026-11-12T18:26:46.862555+00:00 — Intake S164

Added [S164](sources/S164.md) as unread; source synthesis is pending.

## 2026-11-12T18:26:46.864761+00:00 — Intake S165

Added [S165](sources/S165.md) as unread; source synthesis is pending.

## 2026-11-12T18:26:46.867073+00:00 — Intake S166

Added [S166](sources/S166.md) as unread; source synthesis is pending.

## 2026-11-12T18:26:46.868934+00:00 — Intake S167

Added [S167](sources/S167.md) as unread; source synthesis is pending.

## 2026-11-12T18:26:46.870906+00:00 — Intake S168

Added [S168](sources/S168.md) as unread; source synthesis is pending.

## 2026-11-12T18:26:46.872527+00:00 — Intake S169

Added [S169](sources/S169.md) as unread; source synthesis is pending.

## 2026-11-12T18:26:46.874138+00:00 — Intake S170

Added [S170](sources/S170.md) as unread; source synthesis is pending.

## 2026-11-12T18:26:46.875653+00:00 — Intake S171

Added [S171](sources/S171.md) as unread; source synthesis is pending.

## 2026-11-12T18:26:46.877993+00:00 — Intake S172

Added [S172](sources/S172.md) as unread; source synthesis is pending.

## 2026-11-12T18:26:46.879807+00:00 — Intake S173

Added [S173](sources/S173.md) as unread; source synthesis is pending.

## 2026-11-12T18:26:46.881384+00:00 — Intake S174

Added [S174](sources/S174.md) as unread; source synthesis is pending.

## 2026-11-12T18:26:46.882790+00:00 — Intake S175

Added [S175](sources/S175.md) as unread; source synthesis is pending.

## 2026-11-12T18:26:46.884394+00:00 — Intake S176

Added [S176](sources/S176.md) as unread; source synthesis is pending.

## 2026-11-12T18:26:46.885849+00:00 — Intake S177

Added [S177](sources/S177.md) as unread; source synthesis is pending.

## 2026-11-12T18:26:46.887640+00:00 — Intake S178

Added [S178](sources/S178.md) as unread; source synthesis is pending.

## 2026-11-12T18:26:46.889033+00:00 — Intake S179

Added [S179](sources/S179.md) as unread; source synthesis is pending.

## 2026-11-12T18:26:46.890396+00:00 — Intake S180

Added [S180](sources/S180.md) as unread; source synthesis is pending.

## 2026-11-12 — Three-Mac wireless federation and AWS research

Added [the proposed study](research/three-mac-wireless-federation.md) for the user-reported M4 Air 24 GB, M4 Pro 16 GB and M1 Air 8 GB. Inspected the proposal, successful saved curve/config, current federated/LoRA/transport code and the collaborator M4 16 GB report at remote ref a80a4ac. Added S162–S180 primary-source snapshots/cards with exact reading scopes, including targeted publisher-paper readings, federated LoRA methods, SSH/Tailscale/MLX/Flower docs and official AWS prices. HTML snapshots are labeled text extractions; the Mac-price JSON is a documented regional subset retaining rate codes and response hash.

The study distinguishes historical batch-1 evidence from a proposed matched centralized control, fixes aggregate data exposure, and identifies recipe drift, in-process client execution, float64 payloads and reconstructed-float quantization. All networking, M1 feasibility, cloud performance and convergence remain unmeasured. No training code changed, no cloud resources allocated, and historical snapshots/evidence were preserved. New source scopes supplement S20/S06/S19/S02 without replacing their bytes. Index, state, relevant guides, related work and gaps link the synthesis.

Retrieval failures and recoveries: obsolete Tailscale connection URL recovered through the reference/Markdown URL; unavailable arXiv HTML revisions recovered through FLoRA v1 and the FedNova publisher PDF; obsolete Flower single-machine URL recovered through current deployment/TLS guides. Legacy AWS price endpoints returned 403 and guessed endpoints returned 404; inspecting AWS's pricing-page JavaScript revealed the dedicated-host feed, fetched with urllib and gzip decoding after the web reader failed. No verified Linux/CUDA hourly quote was obtained; the report does not present one. Validation outcome will be appended after checks.

## 2026-11-12 — Wireless research validation

`python tools/wiki.py lint` passed: 180 pages, 148 sources, no errors or warnings. `git diff --check` passed. Verified all previously retrieved source snapshots still match their prior manifest hashes. Independently recalculated payload, chunk count, bandwidth floors, K-dependent communication shares, AWS egress and minimum-day host costs. Read back the report, all source-card generation inputs, price extract and companion canvas. Canvas TypeScript validation passed with the system `tsc --noEmit --project tsconfig.json`; the first attempt used a nonexistent canvas-local compiler and was recovered with the installed compiler. No tests or hardware benchmarks were claimed from these structural/arithmetic checks.

## 2026-11-12 — Constrain the active study to the three owned Macs

The user ruled out a separate AWS coordinator and asked to assume only the M4 Air 24 GB, M4 Pro 16 GB and M1 Air 8 GB. Updated [the study](research/three-mac-wireless-federation.md), state, Wi-Fi guide and index: the M4 Pro hosts both a GPU client and the coordinator; the Airs connect over SSH on a reachable LAN or optionally Tailscale across networks. Coordinator failure pauses/replays from a committed checkpoint; no fourth host, rented workers or automatic election is proposed. The earlier AWS research remains explicitly background, and source snapshots/prior log entries are unchanged. The companion calculator now fixes two remote clients and shows aggregate Mac-to-Mac traffic instead of cloud egress.

## 2026-11-12 — Specify the first federated pilot recipe

Clarified [the proposed study](research/three-mac-wireless-federation.md): microbatch 1, accumulation 1 and local effective batch 1 on all clients; K=32 initial synchronization, with K=8/128 comparisons and K=1 control. Distinguished 96 example presentations per full round from one global minibatch. With 1,366/1,365/1,365 shards and explicit epoch-boundary tails, calculated 43 rounds/epoch and 129 total at K=32 (rather than the balanced idealization of 128). Updated the companion recipe view. No training configuration/code was changed and no optimum or hardware fit is claimed.

## 2026-11-12 — Correct the uniform-work recommendation

The user identified that equal microbatch/accumulation/local work behind a barrier would leave faster M4s idle. Revised [the study](research/three-mac-wireless-federation.md) and [heterogeneity guide](guides/heterogeneity.md): uniform batch-1 settings are a control only. The proposed main arm profiles actual device throughput/memory, chooses per-device microbatch/accumulation settings to balance effective-update times, keeps common K initially, and allocates proportional random shards of the shared public corpus with objective-based weights. The 1/2/4 batch ratio is explicitly illustrative and unmeasured. Larger total batches require new round counts, data-progress schedule mapping and a matched centralized control; old batch-3/96-example/129-round figures apply only to the uniform arm. No training code or historical evidence changed.

## 2026-11-12T21:41:09.411536+00:00 — Intake S181

Added [S181](sources/S181.md) as unread; source synthesis is pending.

## 2026-11-12T21:41:09.415232+00:00 — Intake S182

Added [S182](sources/S182.md) as unread; source synthesis is pending.

## 2026-11-12T21:41:09.418408+00:00 — Intake S183

Added [S183](sources/S183.md) as unread; source synthesis is pending.

## 2026-11-12 — Implement remote federation with a reused Flower transport

The user deferred hardware batch/accumulation, shard/weight and synchronization calibration; pinned it in [the roadmap](project/roadmap.md). Added the [Tailscale runbook](guides/tailscale-federation.md), explicit pilot config, resident local trainer, signed bounded fp32 exchange, stable logical identities, fixed-cohort commits and process-restart recovery. The Pro runs coordinator plus its own worker. GPU/combined execution is implemented with preflight; split plans have six identities, but actual split training is rejected until standalone ANE Qwen training exists. No AWS coordinator, silent fallback, physical cluster or convergence claim.

At the user's explicit request, an independent sub-agent inspected existing libraries. Adopted published `flwr==1.43.0` for concurrent RPC/array transport instead of retaining a newly drafted custom HTTP service. The compatibility boundary preserves resident models; modern lifecycle and default aggregation/recovery behavior did not establish our required semantics. Added S181 CLI reference, S182 published metadata and S183 exact source excerpts from the verified wheel; updated source reading scopes, index/backlinks and architecture/transport/state. Failed Tailscale setup-page and Flower GitHub release-tag lookups were recovered through the official CLI reference and published wheel respectively. The first local Tailscale status parser mishandled a null peer list; the corrected read reported Running/online and zero listed peers. No account/network policy was changed.

[Validation record](../evidence/tailscale-federation-2026-11-12/README.md): `python -m pytest -q` passed 106 tests with 8 opt-in skips; the targeted MLX/ANE suite passed three tests. Cached pinned Qwen3 GPU and GPU+ANE forward/backward preflights passed on local Mac16,12 / M4 / 24 GiB / macOS 26.5; combined program mask was 0x4 with one suffix forward and backward. No independent new power attribution. The new tests exposed an optimizer restore bug (empty frozen-module containers), fixed using the public optimizer init API; they also exposed macOS fork/gRPC interference in upstream wrapper analytics, bypassed via the pinned core client session. Raw logs retain the final successful scope and explain failures/recovery. Ruff and lock checks pass; immutable Python research snapshots are excluded from style lint rather than edited. Wiki lint result is appended after structural validation.

## 2026-11-12 — Remote federation structural verification

Wiki lint passed with 184 pages, 151 sources and no errors/warnings. Diff whitespace and ruff checks passed. All previously retrieved source snapshots still match their original hashes; no tracked historical evidence was edited. The retained cached full-Qwen GPU/combined preflight plans match the current implementation/config hashes. GPU, combined and split plan commands emit 3/3/6 identities; actual split startup is rejected before creating a run directory. Dependency lock remains consistent. These checks do not establish M1 readiness or a physical three-Mac training result.

## 2026-11-12 README setup for Tailscale federation

Expanded the [README](../README.md#train-across-different-networks) into a complete three-Mac Tailscale setup. It covers tailnet access, TCP 8765, identical checkouts and dependencies, private token entry, per-Mac GPU checks, coordinator and worker commands, combined-mode changes, blocked split training, outputs, troubleshooting, and restart steps. Separated the synthetic HTTP demo's instructions and recovery semantics from the remote Flower path. Corrected stale README claims about LoRA and ANE availability against the existing [validation record](../evidence/tailscale-federation-2026-11-12/README.md). Hardware calibration remains a TODO, and no new physical training result is claimed.

## 2026-11-23 Coordinator on the M4 Air 24 GB

The user moved Tailscale coordination from the M4 Pro to the M4 Air 24 GB. [configs/federation.yaml](../configs/federation.yaml) now has `coordinator: m4-air`. The plan loader rejects a coordinator that is not a configured machine. Client IDs are unchanged: `m4-air-gpu` still trains on the Air; `m4-pro-gpu` and `m1-air-gpu` are workers only.

Updated the [README](../README.md#train-across-different-networks), [Tailscale runbook](guides/tailscale-federation.md), [architecture](project/architecture.md), [state](project/state.md), [Wi-Fi guide](guides/wifi.md), and [three-Mac study](research/three-mac-wireless-federation.md). Earlier log entries that named the Pro as coordinator remain historical. No Tailscale account, tailnet policy, or secret was changed. No physical three-Mac run is claimed.

## 2026-11-23 Load MACREDUCE_TOKEN from .env

Added tracked [`.env.example`](../.env.example) at the project root. `macreduce` loads a local `.env` without overriding an already-exported token and without printing values. `.env` stays gitignored. The README and Tailscale runbook now copy the example file instead of a silent `read` prompt.

## 2026-11-23 Package layout under src/macreduce

Moved the flat module list into `cluster`, `train`, `federation`, `ane`, `serve`, and `observe`. `cli.py` remains the composition root. No training, transport, or recovery behavior is claimed to have changed; this is a layout refactor. Wiki links that pointed at the old file paths were updated so they resolve. Earlier log prose is otherwise unchanged.

## 2026-11-23 Ruff gates and pre-commit hook

Enabled the explicit Ruff select set in `pyproject.toml` and a tracked Git hook at `.githooks/pre-commit` that refuses commits unless `ruff check .` and `python -m pytest -q` both pass. Install with `sh tools/install-git-hooks.sh`. MLX tests stay opt-in. No training result is claimed.

## 2026-11-24 Merge Flower/Tailscale branch to main

GitHub pull request #3 (`gautam/tailscale`) merged to `main` as `15b79c3`. The branch had been pushed without an open PR; the merge used a newly opened PR after review. `.env` was not tracked.

## 2026-11-25 Record the 2026-11-24 three-Mac GPU pilot

On 2026-11-24 the M4 Air 24 GB, M4 Pro 16 GB, and M1 Air 8 GB completed `macreduce federation` in GPU mode: three rounds, two local AdamW steps, pinned Qwen3-0.6B-4bit LoRA, `committed_version: 3`, 0 failures. Coordinator on the Air. About twenty minutes of wait before the Pro joined, then 61 s / 55 s / 87 s round barriers. Air local steps were 1–4 s. Evaluation was skipped. Tailscale path, energy, and M1 three-epoch memory are unknown, not zero.

Added [experiment report](experiments/2026-11-24-three-mac-gpu-federation.md) and [evidence](../evidence/tailscale-federation-2026-11-24/README.md) with receipts, hashes, and redacted Air terminals. Adapter tensors stay in gitignored `runs/`. Updated state, index, roadmap (GPU-pilot checkbox), Tailscale runbook, transport, architecture, three-Mac study, gaps, Wi-Fi guide, heterogeneity guide, and README verification paragraph. Combined GPU+ANE, split, and the three-epoch curve remain unrun. `python tools/wiki.py lint` passed: 185 pages, 151 sources, no errors or warnings. Structural lint is not a novelty or quality claim.

## 2026-11-27T23:36:19.291047+00:00 — Intake S184

Added [S184](sources/S184.md) as unread; source synthesis is pending.

## 2026-11-27T23:36:19.337439+00:00 — Intake S185

Added [S185](sources/S185.md) as unread; source synthesis is pending.

## 2026-11-27T23:36:19.382378+00:00 — Intake S186

Added [S186](sources/S186.md) as unread; source synthesis is pending.

## 2026-11-27 — Training optimization study after the three-Mac run

Committed the 2026-11-24 record first (`8790e34`). Read the full text of DiLoCo v3 ([S184](sources/S184.md)), Streaming DiLoCo v1 ([S185](sources/S185.md)), and FFA-LoRA v1 ([S186](sources/S186.md)); reading scopes are on each card, and the abstract-only S04/S05 cards now point to them. Added `tools/bench_local_step.py` and `tools/delta_codecs.py`. On the M4 Air, packed 512-token compiled steps ran 558 target tok/s against 432 for the current line-per-step eager step; batch 4 gave 509; gradient checkpointing cost 27–29%. On the Air's recorded deltas, int8 g64 error was 0.3–0.4% and int4 5–7%; the deltas are dense. MLX AdamW defaults to no bias correction, which explains the round-0 delta maximum. Wrote the [training optimization strategy](research/training-optimization-strategy.md) and linked it from the index, roadmap, gaps, three-Mac study, and adapter guide. Record: [evidence/training-optimization-2026-11-27](../evidence/training-optimization-2026-11-27/README.md). No convergence run, Pro/M1 measurement, or transport measurement was made.

## 2026-11-27 — Per-Mac compute dtype, int8 wire, K = 8

Compute dtype is now a per-client setting: bfloat16 on the M4s (matches the 4-bit Qwen3 scales; fp16 input promotes those matmuls to fp32), float16 on the M1 (bf16 is emulated there). Snapshots stay fp32; the wire stays int8 with error feedback. Local steps are 8 packed rows so the smaller payload buys more aggregations rather than fewer. Combined ANE still requires float16. Not yet run on three Macs.

## 2026-11-27 — Implement packed int8 federated training

`configs/federation.yaml` now uses 32 local steps, packed 512-token rows, int8 gRPC payloads with error feedback, and keeps two worker generations. Master LoRA/AdamW stay fp32; the coordinator still commits fp32. GPU clients compile the packed step. Transport tests still run the fp32 path bit-exactly; a new int8 numerical-client test and `tests/test_wire.py` cover the codec. 113 default tests passed. No three-Mac run of this config yet.

## 2026-11-28 — Retain M1 int8 worker metadata and failure excerpts

Added [curated M1 records](../evidence/tailscale-federation-2026-11-28-m1-int8/README.md): final worker receipt, three available trainer metadata files, hostname-redacted Tailscale snapshots, and clearly separated user-provided earlier failure excerpts. The later worker prepared three rounds / 24 updates; coordinator commits are not verified. Original JSON copies have SHA-256 provenance. Tensors, datasets, credentials, personal paths and peer names are excluded; source run files and historical evidence are unchanged. No training or code changes. Indexed the report without promoting whole-cohort status.

Validation: `python tools/wiki.py lint` passed (189 pages, 154 sources, no errors or warnings). JSON/JSONL parsing, byte equality for the four verbatim metadata copies, and targeted credential/address/personal-path checks passed. Structural and redaction checks do not establish training correctness.

Collection correction before commit: the user supplied a later-session terminal excerpt in the workspace, replacing the earlier failure excerpts. Retained and anonymized that supplied output instead; it covers rounds 2–3 and clean shutdown, with final-round metrics matching worker.json. Startup and round-1 terminal output remain unavailable. Updated the evidence report accordingly.

## 2026-11-29T05:24:53.954991+00:00 — Intake S187

Added [S187](sources/S187.md) as unread; source synthesis is pending.

## 2026-11-29T05:24:53.999641+00:00 — Intake S188

Added [S188](sources/S188.md) as unread; source synthesis is pending.

## 2026-11-29T05:24:54.042163+00:00 — Intake S189

Added [S189](sources/S189.md) as unread; source synthesis is pending.

## 2026-11-29T05:24:54.083508+00:00 — Intake S190

Added [S190](sources/S190.md) as unread; source synthesis is pending.

## 2026-11-29T06:00:00+00:00 — Three-Mac packed int8 run, fixes, evaluation, schedule, unequal-K research

Inspected scope: coordinator and M4 worker artifacts of run `9c70a741` in gitignored `runs/federation-gpu-int8/`, the user-committed M1 record, the Pro terminal, and code commits `e87b520` through `87237d3`.

- **Observability (code, before the run):** `e87b520` per-client compute, encode, bytes and peak memory in receipts and `rounds.jsonl`; `4aca6f4` progress lines and ETA; `d23610a` tqdm bars and `tailscale status --json` path snapshots (direct, derp, peer-relay, idle; no addresses).
- **Failures and correction:** two attempts failed in round 1 with an M1 `nonfinite local update`. `129644c` disabled the compiled step on the M1; that diagnosis was wrong (the eager path also produced NaN at step 2). Root cause, reproduced on the Air: float16 LoRA weights and AdamW state, where eps 1e-8 is zero. `87237d3` keeps trainables and optimizer state float32, casts only the frozen base, runs a two-update preflight, and reverts the M1 override.
- **Measured run:** 3/3 rounds, 0 failures, waits 61.6/52.0/39.5 s, M1 compute 23–37 s, M4 5–8 s, 5,827,584-byte int8 updates, direct path every round. Evidence: [evidence/tailscale-federation-2026-11-28-int8](../evidence/tailscale-federation-2026-11-28-int8/README.md) (new; the M1 record from `f16f5b5` is unchanged). Report: [2026-11-28 experiment](experiments/2026-11-28-three-mac-int8-federation.md).
- **Measured, eval cost:** untrained base, full WikiText-2 validation (2,461 lines, batch 8) on the M4 Air: loss 4.1908, perplexity 66.07, 556 s. Full test was not timed (interrupted).
- **Implemented after the run:** coordinator-side evaluator process (`federation/evaluate.py`): fixed seeded validation subset every 10 rounds, full validation + test after round 100, `evaluations.jsonl`; crash stops the coordinator. Config: 100 rounds × 8 steps (each client has 266–273 packed rows, so about three epochs), recipe-default 300-step warmup + cosine to 1e-6, M1 gradient checkpointing off. Real-MLX smoke test of the evaluator on the 3-round adapter passed (3 batches). The 100-round run is not done.
- **Ingested:** [S187](sources/S187.md) FedProx, [S188](sources/S188.md) SCAFFOLD, [S189](sources/S189.md) async Local-SGD, [S190](sources/S190.md) HALoS. Synthesis: [heterogeneous local steps](research/heterogeneous-local-steps.md), proposed, not enabled. Updated state, roadmap, gaps, strategy, three-Mac study, heterogeneity, Tailscale and transport guides, index, README.

## 2026-11-29T21:40:00+00:00 — Decision 0004: 32 local steps, data-size presets, MLflow tracking

Inspected scope: `configs/federation.yaml`, `src/macreduce/federation/*`, the single-Mac telemetry (`observe/telemetry.py`, `evidence/qwen3-0.6b-curve/`), mactop 2.1.5 JSON output, MLflow 3.18.0 server flags.

- **Decided by the lead:** 32 local steps per round. `--data-size 4096|12288|both` selects a preset (25 or 80 rounds, about three epochs each; `both` runs 4096 then 12288). Packed rows per Mac, measured with the pinned tokenizer: 273/272/266 for 4,096 lines, 863/833/845 for 12,288.
- **Implemented:** MLflow tracking (`tracking.py`): one run per role, client and data size, workers nested under the coordinator, resumed by tags. Per-step training curves, per-round timing/energy/network, `mactop` system samples every 2 s, evaluation perplexities, JSONL artifacts at the end. `macreduce federation tracking-server` runs `mlflow server` on the Air's Tailscale address with SQLite under `runs/mlflow/`. Extras: `tracking` (mlflow-skinny 3.18.0) on all Macs, `tracking-server` (mlflow 3.18.0) on the Air.
- **Verified:** 124 tests pass, including a loopback Flower run that logs to a temporary MLflow store, and parsing of real mactop lines. A real-GPU three-worker smoke test against a live MLflow server was **not** run: this Mac's disk had 117–188 MB free, and Tailscale here was logged out. The MLflow server itself started and answered `/health` on loopback.
- Record: [decision 0004](decisions/0004-federated-run-configuration.md); runbook and metric table in the [Tailscale guide](guides/tailscale-federation.md).

## 2026-11-29T22:30:00+00:00 — Single-Mac GPU smoke test of decision 0004 over Tailscale

Inspected scope: one M4 Air running the MLflow server, the coordinator and all three worker identities (`m4-air-gpu`, `m4-pro-gpu`, `m1-air-gpu`) as separate GPU processes over its own Tailscale address. Throwaway config: 4 local steps, 2 rounds, 2-step warmup, a 2-batch validation subset, validation/test cut to 48 lines. This checks wiring, not M1 or Pro hardware, and not training quality.

- **Measured:** both rounds committed (barrier about 12 s, about 10.5 s compute per worker for 4 steps while sharing one GPU), each update 5,827,584 B. All four MLflow runs FINISHED, with the three workers nested under the coordinator and 0 failed sends. Logged: `train/loss`, `train/grad_norm` and `train/learning_rate` (8 points per worker); `round/*`; `net/*`; `client/*`; the validation subset at versions 0/1/2 (ppl 44.6 → 33.1 → 28.7 on 16 lines); final full validation (28.6) and test (41.4) on the cut files; JSONL artifacts uploaded.
- **Found and fixed:** port 5000 on macOS is the AirPlay Receiver (`403`, `Server: AirTunes`). `tracking-server` now defaults to 5050, and the guide was updated. Three concurrent mactop instances on one Mac produced no samples: only one worker got `sys/*`, and a standalone 3-instance test gave 0 bytes. `system-summary.json` used to say `running` in that case; it now says `no samples (another mactop running?)`, and the MLflow tag is updated. Tonight's layout has one worker per Mac, so one mactop per Mac.
- **Not verified:** the real Pro and M1 workers, 32-step rounds, full-size evaluation timing inside a run, and `--data-size both` across a live phase change (covered only by the loopback unit test).

## 2026-11-30 — Record the 4,096-line three-Mac packed int8 GPU run

Inspected scope: gitignored `runs/federation-4096-2026-11-29/{coordinator,m4-air-gpu}/data-4096/`, MLflow artifacts for coordinator `8cd7cdec…`, Air `66e9c8c5…`, Pro `0e5b2811…`, `configs/federation.yaml` / plan in `state.json` (`implementation_sha256` `c7399197…`, run `dbb69adb-f856-49ed-9141-ce113f680347`). M1 local directory was not on this Air.

- **Measured:** 25/25 rounds, 3/3 clients, 0 failures, int8 5,827,584 B, Tailscale `path=direct` every round. Wall 48:59; M1 compute 73.6%; barrier tail after M1 compute 16.0%; round-1 join 9.9%. Full val ppl 25.83 (307 batches), full test 25.10 (361 batches). Tokens 1,228,800. Air/Pro system energy ~14 W averaged over mactop windows. Pro worker artifacts were already in MLflow; Air `system.jsonl` is local-only (tracking close does not upload it).
- **Unknown:** M1 `worker.json` peak memory and energy; M1 MLflow run never created. Coordinator peak_memory copies 2.26 GB onto the M1 receipt and is not trusted for that client.
- **Not claimed:** 25.10 vs collaborator-reported 23.30 is not a matched packed control. Unequal-K not run. `--data-size 12288` not run.
- Report: [wiki/experiments/2026-11-29-three-mac-4096-federation.md](experiments/2026-11-29-three-mac-4096-federation.md). Raw (hostnames redacted): [evidence/federation-4096-2026-11-29](../evidence/federation-4096-2026-11-29/README.md). Updated index, state, roadmap, 0004, Tailscale and heterogeneity guides, strategy, heterogeneous-K Stage 0, three-Mac study, gaps, experiments plan.

## 2026-11-30 — Packed single-Mac control command

Inspected scope: `federation/backend.py`, `state.py`, `evaluate.py`, `configs/federation.yaml`, the 2026-11-29 report.

- **Implemented:** `macreduce federation local` trains one GPU client on the **full** WikiText-2 prefix (not a 1/3 shard), packed 512-token rows, 25 × 32 AdamW steps, the same warmup+cosine as the federated plan, coordinator-style evaluation, optional MLflow. No Flower, no int8, no FedAvg. `RunState.advance` writes adapter versions; `partition=full` keeps prefix order for packing. Resume restores `trainer/`.
- **Not measured at that log time:** no 800-step GPU run of this command yet.

## 2026-11-30 — Packed single-Mac 4,096-line control measured

Inspected scope: `runs/packed-local-4096/data-4096/{evaluations,rounds,state}.jsonl`, compared to [evidence/federation-4096-2026-11-29](../evidence/federation-4096-2026-11-29/README.md) (same val/test `split_sha256` and `data_hash` `fc4f0c8e…`).

- **Measured:** 25 × 32 steps, 813 packed rows, 409,600 tokens, 800 updates, peak mem ~2.30 GB, GPU compute 941 s. Full val ppl **25.20**, full test **24.37**. Subset monotone 61.74 → 23.70. MLflow `cbe1be53…` 54/0. Run `66aeb2b4…`.
- **Compared:** federated test 25.10 is **+0.73** ppl at equal steps and 3× federated train tokens. Historical 23.30 remains unmatched.
- Report: [2026-11-30-packed-local-4096](experiments/2026-11-30-packed-local-4096.md). Raw: [evidence/packed-local-4096-2026-11-30](../evidence/packed-local-4096-2026-11-30/README.md). Updated index, state, roadmap, 0004, strategy, gaps, experiments plan, three-Mac study, Tailscale guide, 2026-11-29 interpretation.

## 2026-11-30 — Worker-first join and per-client peak memory

Inspected scope: `federation/flower.py`, `backend.py`, `cli.py`, loopback tests, [2026-11-29 report](experiments/2026-11-29-three-mac-4096-federation.md) (291 s round-1 timer; coordinator peak 2.26 GB on all three receipts).

- **Implemented:** default `--reconnect-seconds` is 900 so workers can load the model, then wait for the coordinator. `join_s` is wait-for-cohort; `hello_s` is only the ready RPC and FitIns pack. Signed update metrics include `client`, required `peak_memory_bytes`, and `process_maxrss_bytes`; the coordinator logs `client/<id>/peak_memory_bytes` and refuses a FitRes peak that disagrees with that client's envelope.
- **Not measured:** no new three-Mac run, so the 291 s join and copied 2.26 GB M1 receipt in the 2026-11-29 folder are unchanged historical artifacts.
- Guides: [Tailscale runbook](guides/tailscale-federation.md), README start order.

## 2026-11-30 — Token-matched packed local controls

Inspected scope: `federation/local.py`, `cli.py`, `configs/federation.yaml` presets, [2026-11-30 equal-step report](experiments/2026-11-30-packed-local-4096.md).

- **Implemented:** `macreduce federation local --control equal-tokens` sets rounds to (federated rounds × client count) on the prefix union (75 × 32 = 2,400 steps on 4,096 lines). `--control one-shard` keeps 800 steps on that `--client`'s federated IID shard. Default remains `equal-steps` (measured test 24.37). Plan hash includes `control`/`partition` so resume cannot mix arms. Subset eval at version 25 of `equal-tokens` is the 800-step checkpoint; full val/test run at the last round only.
- **Not measured:** no 2,400-step or one-shard GPU run.
- Guides: [Tailscale runbook](guides/tailscale-federation.md), README, 0004, state, roadmap, strategy, gaps, experiments plan.

## 2026-11-30 — Token-matched packed local controls measured

Inspected scope: `runs/packed-local-4096-tokens/data-4096/` and `runs/packed-local-4096-air-shard/data-4096/` vs [equal-step](experiments/2026-11-30-packed-local-4096.md) and [federation 11-29](experiments/2026-11-29-three-mac-4096-federation.md) (same val/test hashes).

- **Measured:** union 2,400 steps, 813 rows, test **25.80** / full val **26.52**; subset best at v25 (23.59) then rose. Air shard 800 steps, 272 rows / 1,365 lines, test **27.55** / full val **28.41**. v0 subset 61.74. MLflow 154/0 and 54/0.
- **Inferred:** extra union tokens overfit (not a better FedAvg baseline). FedAvg 25.10 is **+0.73** vs 800 union steps and **−2.45** vs the Air shard. Cosine for 2,400 steps is longer than the 800-step schedule.
- Report: [2026-11-30-packed-local-token-controls](experiments/2026-11-30-packed-local-token-controls.md). Raw: [tokens](../evidence/packed-local-4096-tokens-2026-11-30/README.md), [shard](../evidence/packed-local-4096-air-shard-2026-11-30/README.md).

## 2026-11-30 All 28 Qwen3 blocks on the Neural Engine (branch edmund/ane-only-training)

Measured on one M4 MacBook Pro 16 GB (Mac16,1, base M4, macOS 15.7.9). Commits `739fa42`, `33987d2` and `c43a235` add one program per block, a placement/backprop/block module split, and a cotangent ladder that starts at peak 256. A sweep against MLX float32 found the engine-side LoRA-A gradient underflowing at peak 1 early in training: minimum cosine −0.27 at step 10. The sweep also affects the one-block `gpu_ane` path on main. A host-float32 LoRA-gradient variant was built and measured, then dropped so computation stays on the engine; it is kept as a patch in the evidence folder.

Residual error 1 (block 2 `down_proj.lora_a`, cosine 0.96 on one row) was traced to the upstream gradient at the massive-activation token. GPU bf16 scores 0.81 on the same row. Both Phase 2 acceptance criteria were met. The 300-step warmup run matched GPU loss within 0.84%. [Experiment report](experiments/2026-11-30-ane-only-backprop.md), [evidence](../evidence/ane-only-training-2026-11-30/README.md). Not claimed: M4 Air or M1 behaviour, longer training, federation with engine clients. Earlier notes called this Mac an "M4 Pro"; it is a base M4 MacBook Pro.

## 2026-11-30 ANE-only Phase 3: trainer config, 28-block smoke run, step breakdown (branch edmund/ane-only-training)

`placement.ane_layers` and `placement.ane_buckets` now flow from YAML to `enable_ane_suffix`. `run_lora` takes an `AnePlacement` in place of the `ane_lora` flag, which keeps it within the ruff argument ceiling. Options other than the defaults are refused unless the placement mode is `gpu_ane`.

On the M4 MacBook Pro 16 GB, the 500-step smoke run with all 28 blocks on the Neural Engine matched the block-27 smoke run within 1%: validation loss 3.1742 against 3.1767, test perplexity 23.015 against 23.088. It ran 3.0 times slower per step, because unpacked rows are padded to 512.

A single-step breakdown on packed rows found 769 ms per step: 475 ms engine execution, 164 ms GPU head and loss, about 82 ms glue and conversions, and 38 ms AdamW. GPU only takes 728 ms. The raw run directory is git-ignored; the summary keeps the full result, including history, because the raw files were never committed. [Smoke row and table](../evidence/M4_16GB/README.md#smoke-run-with-all-28-blocks-on-the-neural-engine), [Phase 3 evidence](../evidence/ane-only-training-phase3-2026-11-30/README.md). Not claimed: other Macs, federation with engine clients, longer runs.

## 2026-11-30 ANE-only Phase 4: Neural Engine clients in the Flower federation (branch edmund/ane-only-training)

Merged `origin/main` at `e935ce5` into the branch. Code merged cleanly; wiki index, log and state were resolved by keeping both sides. Added the `ane` federation device and mode: every decoder block runs on the Neural Engine, while embedding, head, loss and AdamW stay on the GPU. Engine clients must compute in float16. `split` (a `gpu` plus an `ane` client per Mac) is no longer refused. Two stale opt-in hardware assertions were fixed (a 300-step warmup on a 2-update test; LoRA expected float16 after `87237d3`).

Measured on the M4 MacBook Pro 16 GB:
- Default suite 141 passed and 13 skipped; the resident-client hardware test passed for `gpu`, `gpu_ane` and `ane`.
- Real `ane` preflight passed in 81 s with 28 engine blocks and 0 GPU blocks.
- A concurrent `split` preflight passed and raised system-wide used memory by about 7.1 GiB to 14.45 of 16 GiB, with other applications open.

[Evidence](../evidence/ane-only-training-phase4-2026-11-30/README.md). [Decision 0005](decisions/0005-ane-only-placement.md) records why embedding, head, loss and AdamW stay on the GPU, the options for each part, and what that choice costs. Not claimed: M4 Air or M1 behaviour, a federated run with engine clients, sustained memory.

## 2026-11-30 Rebase edmund/ane-only-training onto main

At the reviewer's request the branch was rebased onto `origin/main` at `36a7f95`. The earlier merge commit is gone and the 11 branch commits now sit on main in a line (PR #4). Conflicts:
- Wiki index, log and state: both sides kept.
- `tests/test_remote_federation.py`: main's new local-control tests kept, alongside the branch's `ane` test.
- `cli.py`: main's `local` command kept without the old split refusal; its GPU-only message now also names `ane`.

After the rebase:
- ruff passed, pytest 147 passed and 13 skipped, wiki lint clean, opt-in ANE and resident-client hardware tests 24 passed.
- Real `ane` and `gpu_ane` preflights passed.

Every branch commit has a new hash. Earlier entries and evidence keep the pre-rebase hashes the measurements ran on. The map is in [the evidence README](../evidence/ane-only-training-2026-11-30/README.md#commit-hashes-after-the-rebase-2026-11-30), for example `c43a235` → `5de9270` and `a847b15` → `03853fa`. The ANE and trainer code is identical for every pair.

## 2026-11-30 — Ingest M1 Air artifacts from the 4,096-line federation run

Inspected scope: `runs/federation-4096-2026-11-29/m1-air-gpu/data-4096/` (`worker.json`, `tailscale.jsonl`, `initial/` + `round-000023/` + `round-000024/` `trainer.json` only). Compared to coordinator `rounds.jsonl` last M1 receipt and the 2026-11-28 M1 worker (checkpointing on).

- **Measured:** M1 `worker.json` shares run `dbb69adb…`, plan `26c2fade…`, start hash `98518890…` with Air/Pro. `prepared_version` 24, `optimizer_updates` 800, `cursor` 800, `compute_dtype` float16, last-round `compute_s` 69.835 s matching the coordinator. `peak_memory_bytes` **2,263,290,082** is the M1 process number (same integer as both M4s). Last `trainer.json` cursor/updates 800. M1 Tailscale: Air `direct` on round-1 and round-3, `idle` otherwise, never `derp`; ~152 / 156 MB cumulative rx/tx to the Air.
- **Correction:** the earlier claim that the coordinator copied 2.26 GB onto the M1 is **wrong**. That integer came from the M1 worker. The 1.36 GB 11-28 peak was with checkpointing; this run had checkpointing off, so the compiled graph peak matches the M4s. 2.26 GB fits in 8 GB unified memory and does not explain 4–7× step time.
- **Unknown:** no `system.jsonl` / `system-summary.json` (energy, GPU%, SoC temp, thermal_state); no `residual.npz`; no terminal log; no MLflow run. Cause of 63–143 s M1 compute spread remains unmeasured.
- **Inferred:** `idle` with growing byte counters is a quiet Magicsock, not relay. Missing mactop/MLflow is consistent with unset `MACREDUCE_TRACKING_URI` and/or no `mactop` on that Mac, not proven without the terminal log.
- Evidence: [federation-4096-2026-11-29](../evidence/federation-4096-2026-11-29/README.md) (`worker-m1-air.json`, `tailscale-m1-air.jsonl`). Report, state, roadmap, gaps, heterogeneity, index updated.

## 2026-11-30 — Wire three-Mac GPU+ANE and split on the K=32 recipe

Inspected scope: Edmund's `ane` / `gpu_ane` / `split` plan (decision 0005, Phase 3–4 evidence), ANEForge 0.4.0 `compile(compress=)` and `_targets.native_streams`, [S57](sources/S57.md), [S94](sources/S94.md), federation `tracking.py` / `flower.py` (sampler gated on MLflow).

- **Decided:** [0006](decisions/0006-three-mac-gpu-ane-and-split.md). Combined = 27 GPU 4-bit blocks + block 27 on ANE. ANE compute fp16 on every chip (no M1 fp32 dataplane). `ane_compress: auto` → int4 on A13, int8 on later families. Split = six clients; M1 checkpoints. Sampler + `steps.jsonl` without MLflow; one mactop per Mac.
- **Not measured:** three-Mac `gpu_ane` or `split` run; compressed vs dense ANE bake step time; M1 8 GB split fit.

## 2026-11-30 — Packed local control accepts gpu_ane, ane, and split clients

Inspected scope: `federation/cli.py` local action (was GPU-only), `local.py`, `--control` round scaling vs client count.

- **Implemented:** `macreduce federation local --mode gpu_ane` / `ane` / `split`. Default `--client` is the coordinator Mac's only identity; split requires `m4-air-gpu` or `m4-air-ane`. Same 25×32 recipe, no Flower/int8/FedAvg. `equal-tokens` is 75 rounds on 3-client modes and 150 on split.
- **Not measured:** any engine local packed curve.

## 2026-11-30 — Packed local evaluation uses the training placement

Inspected scope: `federation/evaluate.py` (`mx.set_default_device(mx.gpu)` + mlx-lm load, no ANE suffix), `local.py` spawned evaluator.

- **Fixed:** packed `federation local` scores validation/test on the training client (`gpu` / `gpu_ane` / `ane`) in-process. Flower coordinator eval stays GPU for cross-mode ppl. `macreduce federation evaluate --replace` re-scores existing snapshots (for a run whose eval child already loaded GPU).
- **Not measured:** ANE vs GPU perplexity on the same adapter.

## 2026-11-30 — Packed local ANE 800 steps, GPU eval

Inspected scope: `runs/packed-local-4096-ane/data-4096/{evaluations,rounds,system}.jsonl` vs [GPU packed local](experiments/2026-11-30-packed-local-4096.md).

- **Measured:** 28-block ANE train, GPU mlx-lm eval. Full test **26.89**, full val **27.89** vs GPU-train **24.37 / 25.20**. Peak MLX **0.80 GB** vs 2.30 GB. Entire run on battery. Report: [2026-11-30-packed-local-ane-4096](experiments/2026-11-30-packed-local-ane-4096.md).

## 2026-11-30 — Three-Mac gpu_ane 25×32 and MLflow eval parent writer

Inspected scope: `runs/federation-gpu-ane/` (all three workers + coordinator), `federation/evaluate.py` spawn MLflow client vs parent `Tracker`.

- **Measured:** Flower `gpu_ane` 25 rounds, 0 failures, GPU-eval test **28.17**, val **28.91**. M4 retries ~1500, M1 0. Peak MLX 4.30 GB. [report](experiments/2026-11-30-three-mac-gpu-ane-4096.md), [evidence](../evidence/federation-gpu-ane-2026-11-30/README.md).
- **Fixed:** eval child no longer calls MLflow; the parent publishes `evaluations.jsonl`. UI: Model training, not GenAI. Local `--mode split` documented as two independent trains (not one-Mac half/half FedAvg).

## 2026-12-01 — Split default is five clients (M1 GPU only)

Inspected scope: `federation/plan.py` `split_devices`, `configs/federation.yaml` `machines.m1-air.split.devices`.

- **Implemented:** `split.devices` lists which of `gpu`/`ane` a Mac starts. Default `[gpu]` on the M1 after a six-worker attempt stalled on M1 ANE. Equal 1/5 weights; new plan hash. Restore six with `devices: [gpu, ane]`.
- **Not measured:** five-client FedAvg. Do not resume a six-client output directory.

## 2026-12-02 — Six-client split stall recorded; five-client pivot

Inspected scope: `runs/federation-split/` coordinator `state.json` / `evaluations.jsonl`, Pro and M1 `terminal.txt`, Air/Pro `tailscale.jsonl`. No `rounds.jsonl`, no M1 ANE worker dir.

- **Measured:** six-identity split, run `0db0ca5e…`, coordinator version 0, v0 val-40 ppl **61.74**. Flower waited 5/6. M4 Pro ANE compiled and reached `ready`; M1 ANE never did (compile of 28 blocks, then interrupt). [report](experiments/2026-12-01-six-client-split-stall.md).
- **Team-reported:** M1 ANE **never initialized** because of **system pressure** on 8 GB with the GPU replica already loaded. That stall is why default split is five clients (`split.devices: [gpu]` on the M1). No mactop series for the failed ANE process.

## 2026-12-02 — Five-client split 25×32 measured (test 26.04)

Inspected scope: `runs/federation-split-5/` coordinator `evaluations.jsonl` / `rounds.jsonl` / five `worker.json` and `system-summary.json`.

- **Measured:** Flower split, five clients, 25/25, 5/0. GPU-eval test **26.04**, full val **26.74** vs GPU FedAvg **25.10 / 25.83** and gpu_ane **28.17 / 28.91**. M4 ANE retries 6323 / 6473; peak MLX 0.82 GB. M1 GPU mean 80.5 s, no mactop. [report](experiments/2026-12-01-five-client-split-4096.md), [evidence](../evidence/federation-split-5-2026-12-01/README.md).
- **Inferred:** 40% ANE in FedAvg plus five-way shards explain +0.94 ppl vs three GPU clients. Do not restore M1 ANE.

## 2026-12-02 — Sticky ANE cotangent peak (256 already first)

Inspected scope: `src/macreduce/ane/backprop.py`, five-client logs (printed peaks 64/16/4).

- **Code:** `BACKWARD_PEAKS` already started at 256 on the five-client run. Each `LayerStats` now keeps `sticky_peak` and `candidate_scales(..., start_peak=)` skips higher rungs; re-probe 256 every 32 rows.
- **Hypothesis:** overflowing blocks stop paying a 256 retry every packed row; five-client ~6300 retries should drop. Unmeasured. LoRA-A quality at sticky 64 vs always-256 is unmeasured.

## 2026-12-02 — Three-client ANE runbook and federation figures

Inspected scope: `federation/cli.py`, `observe/plots.py`, `configs/federation.yaml` `--mode ane`.

- **Implemented:** `macreduce federation figures` and worker-exit PNGs from `system.jsonl` / `steps.jsonl` (energy, memory, latency, GPU-active + ANE power). Runbook commands for three ANE clients under `runs/federation-ane/`.
- **Not measured:** three-Mac Flower `--mode ane`. M1 ANE-only (no GPU replica) is untested; split M1 ANE failed only as a second process.
- **Measured 2026-12-02 on this M4 Air:** `federation check --mode ane --client m4-air-ane --execute` passed (28 blocks, `ane_compress=int8`, mask `0x4`, 2 forward/2 backward, 4 sticky-peak retries). Pro and M1 Tailscale peers were offline.

## 2026-12-03 — Three-Mac ANE-only 25×32 measured (test 27.40)

Inspected scope: `runs/federation-ane/` coordinator `evaluations.jsonl` / `rounds.jsonl` and three `worker.json` / `system-summary.json`.

- **Measured:** Flower `--mode ane`, 25/25, 3/0. GPU-eval test **27.40**, full val **28.37** vs GPU FedAvg **25.10 / 25.83**, split-5 **26.04**, packed local ANE **26.89**, gpu_ane **28.17**. M4 train loss ~2.96; M1 **10.31**. Sticky retries 387 / 389 / 486. Peak MLX 0.82 GB. M1 ANE-only initialized. [report](experiments/2026-12-03-three-mac-ane-4096.md), [evidence](../evidence/federation-ane-2026-12-03/README.md).
- **Inferred:** M1 1/3 of FedAvg is a non-learning adapter. Do not average M1 ANE with M4 ANE until a local M1 ANE packed run learns. M1 `sys_power_ane_w` 0.0 is missing mactop, not zero engine work.

## 2026-12-03 — Unequal K: keep M1 at 32, raise M4 K, FedNova

Inspected scope: [heterogeneous local steps](research/heterogeneous-local-steps.md), GPU FedAvg Air eval-round hitch, packed equal-tokens overfit.

- **Proposed (not enabled):** do not cut M1 below K=32 (more 5.83 MB rounds). Stage 1: K **96 / 80 / 32** (Pro / Air / M1), **K_Air = 32** on rounds that overlap subset eval (6, 11, 16, 21). Applied FedNova `Δᵢ/Kᵢ`. GPU only.
- **Data:** extra M4 K on 4,096 lines repeats the union-2400 overfit (test 25.80 vs 800-step 24.37). For more data, 12288 + cap extra K or speed-proportional shards so extra steps are unique tokens, not extra epochs.

## 2026-12-03 — Priority: both extra K and shards on 12288

Inspected scope: [heterogeneous local steps](research/heterogeneous-local-steps.md), 12288 preset (80 rounds, eval every 10), packed rows 833–863 on equal 4096-line thirds.

- **Proposed (not enabled):** first quality arm is **both**: `--data-size 12288`, K **96/80/32** (Air **32** on eval-overlap **11, 21, 31, …**), shards **46.2/38.5/15.4%** (∝ K), FedNova `Δᵢ/Kᵢ`, pᵢ = token share. GPU only.
- **Inferred:** with shards ∝ K, all three Macs sit at **~6.5 shard-epochs** (not 3). Holding ~3 epochs at this K needs ~27k lines. Do not judge this arm only vs 4096 test 25.10; optional control is uniform-K 12288. Extra K on equal 4096 thirds is systems-only, not first.

## 2026-12-03 — Heterogeneous 12288 K+shards implemented

Inspected scope: `federation/plan.py`, `state.py`, `flower.py`, `backend.py`, `cli.py`, `configs/federation.yaml`, loopback tests.

- **Implemented:** `--heterogeneous` (GPU only) loads FedNova, shards ∝ quiet K 96/80/32, Air K=32 on eval-overlap, round-fraction LR. `rounds.jsonl` records K, pᵢ, FedNova vs FedAvg norms. Same JSONL/mactop/MLflow/figures path.
- **Tested:** CPU Flower FedNova commit and 12288 shard partition. **Not measured:** three-Mac 12288 wall clock or perplexity.

## 2026-12-03 — Five-client split 12288 scheduling analysis

Inspected scope: [2026-12-01 split-5](experiments/2026-12-01-five-client-split-4096.md), coordinator timings, packed union-2400 overfit, [five-client note](research/heterogeneous-split-five.md).

- **Measured recap:** test **26.04**, M1 80.5 s barrier, five-way shards, subset best v15 24.66.
- **Inferred:** 12288 equal-K five-way is **~5 shard-epochs**, not 3. Idle-fill on all five identities + shards∝K is **~11 epochs**. Do not copy 96/80/32 onto split. Prefer 3-GPU `--heterogeneous` for 12288 quality; split-5 only with machine-level extra K (GPU 96/80, ANE 32) or a capped K=48, FedNova, shards ∝ K. Not enabled.

## 2026-12-03 — Split-5 12288 heterogeneous K+shards implemented

Inspected scope: `federation/plan.py`, `configs/federation.yaml`, Flower loopback, [split-5 note](research/heterogeneous-split-five.md).

- **Implemented:** `--mode split --heterogeneous` uses client K **96/32/80/32/32** (eval-overlap Air GPU **32**), shards ∝ K, FedNova, round-fraction LR. Same JSONL/mactop/MLflow/figures as other Flower runs. `ane` / `gpu_ane` still refused.
- **Tested:** plan partition and five-client CPU Flower commit. **Not measured:** five-Mac 12288 wall clock or perplexity.

## 2026-12-04 — Wiki aligned with heterogeneous 12288 GPU and split

Inspected scope: index, state, README, Tailscale runbook, heterogeneous notes.

- **Recorded:** `--heterogeneous` is implemented for `--mode gpu` and `--mode split` at 12288; both unmeasured on the physical Macs. Commands stay in the Tailscale runbook. The `Final Report/` PDF is not in this commit.

## 2026-12-05 — Five-client split 12288 heterogeneous K+shards measured

Inspected scope: coordinator `evaluations.jsonl` / `rounds.jsonl` / `state.json` under `runs/federation-split-5-12288-k-shards/`; Air GPU, Air ANE, and M1 `worker.json` on this Air copy (Pro workers not copied). Redacted JSONL: [evidence/federation-split-5-12288-2026-12-05](../evidence/federation-split-5-12288-2026-12-05/README.md). Report: [2026-12-05](experiments/2026-12-05-five-client-split-12288.md).

- **Measured:** run `b8d05237…`, 80/80, 5/0, FedNova, int8 5.83 MB. Full test ppl **26.54**, full val **27.20**. Subset best v10 **23.29** then rose to ~26. Wall **3:08:31** plus ~23 min finish eval. Pro GPU K=96 mean **70.6 s**. Air GPU extra K was the straggler **43/80** rounds. Air ANE retries **1365**, peak **0.82 GB**. Quality vs 4096 split-5 **26.04** and vs GPU FedAvg **25.10** both worse. Predicted 2.2 h wall falsified.
- **Inferred:** ~8.6 shard-epochs overfit; do not extra-K the eval-host Air GPU; ANE is a down-weighted M4 replica, not the quality path. GPU `--heterogeneous` 12288 remains unmeasured. Pro worker trees were not on this Air copy.
