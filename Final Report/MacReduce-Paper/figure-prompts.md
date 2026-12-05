# Replacement prompts for the MacReduce paper

Each prompt describes one figure in the eight-page paper. Supply the named files from the repository when a prompt calls for measured curves. The existing PDFs can also serve as data references. Export each replacement as a tightly cropped vector PDF with embedded fonts. Use the corresponding filename in `figures/` and retain the original aspect ratio to preserve the paper's pagination. The source can be rebuilt with `latexmk -pdf paper.tex` from this directory.

## Shared style prompt

Create a publication figure for a single-column NeurIPS paper with a 5.5-inch text width. Use a white background, restrained color, and readable sans-serif labels. Keep axis text at least 7 pt at final print size where possible. Use navy for the M4 Air or a GPU reference, teal for ANE or the M4 Pro, and brick red for the M1. Distinguish overlapping lines with dashes and markers as well as color. Use direct labels or a compact legend. Put the panel letter at the top left. Keep the artwork free of a figure-wide title because LaTeX supplies the caption. Do not smooth the timing traces or create values between recorded points. Display missing data as a labeled marker or gap.

## Figure 1 — Apple Silicon and the ANE datapath

**Replace** `ane-architecture.pdf` · landscape, approximately 3.2:1.

**Prompt.** Make a two-panel technical block diagram. Put the Apple Silicon system on the left quarter. Draw CPU, GPU and ANE as three separate blocks with bidirectional connections to the SoC interconnect, then connect the interconnect to shared unified DRAM. Put an expanded functional ANE diagram on the right. Draw activation tiles through an input buffer and weight tiles through a kernel extraction block, both feeding parallel fp16 multiply-add lanes. Show the lanes feeding a wide accumulator that holds partial sums across tiles. Draw a feedback arrow from the accumulator to the arithmetic lanes. Draw the forward path from the accumulator through an activation/postprocess block to output write-back. Show a DMA and compiler-managed on-chip SRAM block staging tiles and carrying the output back. Draw a separate planar ALU block for elementwise add, multiply and compare, with a bidirectional connection to the local buffer. Use color to separate arithmetic from memory movement. Avoid precise lane counts or physical routing for M4. Show this as a functional schematic informed by Apple’s planar-engine patent and the M1 reverse-engineering chapters, not a die photograph.

**Sources.** [Apple's planar-engine patent, Figures 2–5](https://patents.google.com/patent/US20210103803A1/en), [ANE Datapath and MAC Geometry](https://ane-guide.readthedocs.io/en/latest/part-6-silicon/20-datapath-mac.html), [ANE Memory Hierarchy](https://ane-guide.readthedocs.io/en/latest/part-6-silicon/21-memory-hierarchy.html).

## Figure 2 — Three Macs, Tailscale, Flower, and MLflow

**Replace** `training-setup.pdf` · landscape, approximately 2.5:1.

**Prompt.** Show three simplified laptop icons in a star. The two remote laptops are a base-M4 MacBook Pro with 16 GB, two local shards, and separate GPU and ANE clients, and an M1 MacBook Air with 8 GB, one shard, and one GPU client. On the right, put a base-M4 MacBook Air with 24 GB, local GPU and ANE clients, and two local shards. Inside that host, draw the Flower coordinator on TCP 8765 and a distinct MLflow tracker on TCP 5050. Use solid two-way lines through Tailscale for the global adapter and client deltas, and dotted one-way lines for client telemetry headed to the tracker. Label the coordinator's tasks as aggregation, checkpointing and GPU evaluation. Clarify that each client holds a complete model replica. Do not draw a direct training link between the remote Macs or imply that all hosts exported every metric.

**Source.** `wiki/guides/tailscale-federation.md`, `configs/federation.yaml`, and Figure 2's caption.

## Figure 3 — Where each model block runs

**Replace** `placement.pdf` · wide and short, approximately 4.0:1.

**Prompt.** Draw an aligned three-row placement matrix for one 28-block Qwen3 replica. Column headings are Embedding, Decoder blocks 0–26, Decoder block 27, and Head + loss + AdamW. The GPU row puts all four stages on the GPU. The one-block suffix row puts only block 27 on the ANE. The 28-block ANE row puts both decoder columns on the ANE and leaves embedding, head, loss and AdamW on the GPU. Label every block with its engine and distinguish GPU in blue from ANE in teal. Note that ANE blocks run both forward and backward, with CPU-side dispatch, buffer preparation, gradient scaling and retry logic. Depict a split host as two independent replicas only if there is space for a small note outside the matrix.

**Source.** `wiki/decisions/0005-ane-only-placement.md` and `wiki/decisions/0006-three-mac-gpu-ane-and-split.md`.

## Figure 4 — Single-Mac GPU rail power and backward parity

**Replace** `power-and-parity.pdf` · two panels, approximately 3.3:1.

**Prompt.** On the left, plot both M4 MacBook Pro GPU-rail traces as means over 60-second bins. Plot watts on the vertical axis and minutes since each trace began on the horizontal axis. Keep the GPU-only and one-block-suffix runs their actual lengths. Run averages are 13.08 W and 9.00 W respectively. Keep the training and evaluation portions of each trace and distinguish this GPU rail from host energy. On the right, plot the absolute percent difference in training loss between GPU and 28-block ANE runs over each matched 10-step window during a 300-step warmup. Draw a dashed horizontal threshold at 1% and retain the observed maximum of 0.839% in steps 11–20. These panels compare different experiments: the left uses an ANE suffix and the right uses all 28 blocks on the ANE.

**Sources.** `evidence/M4_16GB/gpu/2026-11-10T01-09-44/prometheus.jsonl`, `evidence/M4_16GB/gpu_ane/2026-11-10T02-03-55/prometheus.jsonl`, and `evidence/ane-only-training-2026-11-30/phase2/criterion2_compare.json` (`windows[].rel_diff × 100`).

## Figure 5 — Validation trajectory and pooled controls

**Replace** `quality.pdf` · two panels, approximately 3.0:1.

**Prompt.** On the left, draw validation-subset perplexity for the 4,096-record federations at rounds 5, 10, 15, 20 and 25. Use lines with distinct markers for GPU, five-client split, 28-block ANE, and one-block suffix. The round-zero scores cluster around 61.7 and sit outside the plotted scale. Mention that in the caption or a scale note. On the right, draw a horizontal dot plot of full-test perplexity. Use the four values in order: pooled GPU at 800 steps **24.37**, three-GPU FedAvg at 800 steps per client **25.10**, pooled GPU at 2,400 steps **25.80**, one GPU shard at 800 steps **27.55**. Mark the two middle points as having 1,228,800 supervised tokens each. Label axes explicitly as subset validation perplexity or full-test perplexity.

**Sources.** `evaluations.jsonl` in `evidence/federation-4096-2026-11-29/`, `evidence/federation-gpu-ane-2026-11-30/`, `evidence/federation-ane-2026-12-03/`, `evidence/federation-split-5-2026-12-01/`, and the three `evidence/packed-local-4096-*` controls. Use the 40-batch validation rows for the curves and the full test rows for the dots.

## Figure 6 — Where wall time goes

**Replace** `client-time-budgets.pdf` · three panels, approximately 2.8:1.

**Prompt.** Draw three aligned sets of 100% horizontal stacked bars: 25-round three-GPU run (48:59), 25-round five-client split (45:45), and 80-round heterogeneous five-client split (3:08:31). Give every client its own bar. Order rows by M1 GPU, Air GPU, Pro GPU, Air ANE, Pro ANE, leaving absent clients blank. Color timed client compute navy, the compute-time gap to that round’s slowest client pale blue, the leftover collect/transfer barrier tail amber, and time outside the barrier gray. For each round, get the maximum client compute time. The four segments for a client are its own summed compute, sum of the differences to each maximum, sum of barrier minus maximum, and session wall time minus sum of barriers. Divide each segment by session wall time. Label only compute and barrier-tail percentages inside their bars. For the GPU-only panel, the local compute shares are approximately 74%, 25%, and 17%. The three collect/transfer tail shares are approximately 16%, 17%, and 15%. The rows overlap in wall time. Do not label the residual as pure network time or treat the measured durations as hardware utilization.

**Sources.** `rounds.jsonl` in `evidence/federation-4096-2026-11-29/`, `evidence/federation-split-5-2026-12-01/`, and `evidence/federation-split-5-12288-2026-12-05/`. Use `clients[id].compute_s` and `barrier_s`.

## Figure 7 — Falling validation quality and local client loss

**Replace** `heterogeneous.pdf` · five panels in two rows, approximately 2.7:1.

**Prompt.** Use two wider panels on top and three loss plots beneath. Panel (a) shows the 80-round split's fixed-subset validation perplexity from rounds 10 to 80. Mark the 23.29 minimum at round 10 and show the actual later rise to 25.65 at round 80. Panel (b) shows the M1 and M4 Air GPU compute seconds for each of the 80 rounds, with lines for both hosts. The M1 took longer in the first 20 rounds and the M4 Air took longer throughout the last 20. Panels (c), (d), and (e) show all participating clients' mean local training loss against committed round for the three-GPU cohort, final five-client split, and three-ANE cohort respectively. Keep all five curves together for the split. Use direct labels or low-profile legends. Allow a wider vertical scale in the last panel so the M1 ANE's loss near 10–12 and both M4 ANEs near 3 are visible. Clearly distinguish local loss from validation perplexity. Different clients train on different shards and the two M4 GPUs can run more optimizer steps per round in the final split.

**Sources.** The three `rounds.jsonl` files in `evidence/federation-4096-2026-11-29/`, `evidence/federation-split-5-12288-2026-12-05/`, `evidence/federation-ane-2026-12-03/` for `clients[id].loss` and `clients[id].compute_s`. Use the final split's 40-batch rows in `evaluations.jsonl` for panel (a).

## Figure 8 — Host energy, latency, and accelerator activity

**Replace** `training-telemetry.pdf` · four panels in one row, approximately 3.3:1.

**Prompt.** Produce four compact panels. Keep the data definitions visible. (a) Draw grouped bars for monitored host energy in kJ for all four sessions. In M4 Air / MacBook Pro / M1 order, use GPU 25 rounds **37.3 / 36.4 / unavailable**, split 25 rounds **48.7 / 41.5 / unavailable**, three ANE clients **28.2 / 25.6 / 29.6**, and split 80 rounds **184.6 / unavailable / 138.2**. Put a cross in missing positions. Energy refers to each host's sampled window, once per host, and these are neither equal-length windows nor per-accelerator joules. (b) Draw latency as a horizontal interval plot. Use a dot for the median and whiskers for the 10th and 90th percentiles of per-round compute seconds divided by actual steps. Three-GPU medians for Air GPU, Pro GPU and M1 GPU are **0.80, 0.63, 2.37 seconds per step**. Final-split medians in Air GPU, Pro GPU, M1 GPU, Air ANE, Pro ANE order are **1.39, 0.73, 3.20, 1.50, 1.00**. (c) Overlay GPU active time (%) from all three hosts over all 80 rounds of the final split. (d) Overlay measured ANE rail watts from the two M4 hosts. Label it as power, an activity proxy. The M1 ran only its GPU in that split. Use consistent matching colors for each physical host across panels (a), (c), and (d).

**Sources.** `evidence/federation-*/system-summary-*.json` (`energy_total_j`); `rounds.jsonl` from the three-GPU cohort and final split for latency. In the final split, the single mactop stream for each physical host appears under `m4-air-ane`, `m4-pro-ane`, and `m1-air-gpu` in the coordinator log. Use `sys_gpu_active_pct` and `sys_power_ane_w`. A missing final MacBook Pro energy total can coexist with its round-level GPU and ANE telemetry.

