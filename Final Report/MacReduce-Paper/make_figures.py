#!/usr/bin/env python3
"""Regenerate the paper's vector figures from the repository's measured runs."""

import json
from pathlib import Path

import matplotlib as mpl
import numpy as np

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle

HERE = Path(__file__).resolve().parent
EVIDENCE = HERE.parents[1] / "evidence"
OUT = HERE / "figures"
GPU = "federation-4096-2026-11-29"
SUFFIX = "federation-gpu-ane-2026-11-30"
ANE = "federation-ane-2026-12-03"
SPLIT = "federation-split-5-2026-12-01"
LONG = "federation-split-5-12288-2026-12-05"
SUBSET_BATCHES = 40
BLUE, RED, TEAL, GOLD, GREY = "#245692", "#a53d3d", "#197069", "#9c661d", "#525f6e"
plt.rcParams.update(
    {
        "font.size": 9,
        "font.family": "DejaVu Sans",
        "pdf.fonttype": 42,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.labelcolor": "#243244",
        "axes.edgecolor": "#768495",
        "axes.titlesize": 9.5,
        "legend.fontsize": 8,
        "legend.frameon": False,
    }
)


def rows(name, filename):
    return [json.loads(line) for line in (EVIDENCE / name / filename).read_text().splitlines()]


def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight", pad_inches=0.035)
    plt.close(fig)


def panel(ax, title):
    ax.set_title(title, loc="left", weight="bold", color="#223246")
    ax.grid(axis="y", alpha=0.25, linewidth=0.6)
    ax.set_axisbelow(True)


def setup():
    fig, ax = plt.subplots(figsize=(7.15, 2.82))
    ax.set(xlim=(0, 100), ylim=(0, 42))
    ax.axis("off")

    def box(x, y, w, h, bg, edge):
        ax.add_patch(
            FancyBboxPatch(
                (x, y),
                w,
                h,
                boxstyle="round,pad=.12,rounding_size=.8",
                facecolor=bg,
                edgecolor=edge,
                linewidth=1,
            )
        )

    def label(x, y, value, size=9, color="#223246", *, bold=False):
        ax.text(
            x,
            y,
            value,
            va="center",
            fontsize=size,
            color=color,
            weight="bold" if bold else "normal",
        )

    def laptop(x, y):
        ax.add_patch(Rectangle((x, y), 4, 2.6, fc="#e8f0f7", ec=BLUE, lw=1))
        ax.plot([x - 0.55, x + 4.55], [y - 0.55, y - 0.55], color=BLUE, lw=1.4)

    # The two remote hosts send training results and telemetry to separate services.
    for y, title, identity, memory in [
        (23, "MacBook Pro · M4", "GPU client  +  ANE client", "16 GB  ·  two local shards"),
        (5, "MacBook Air · M1", "GPU client", "8 GB  ·  one local shard"),
    ]:
        box(1, y, 34, 13, "#f6f8fb", "#a5b1bf")
        laptop(3, y + 8)
        label(9, y + 9.3, title, 10, bold=True)
        label(3, y + 5.3, identity)
        label(
            3,
            y + 2,
            memory,
            8,
            GREY,
        )
    box(51, 3, 48, 36, "#f2f7fa", BLUE)
    laptop(53, 33)
    label(59, 34.5, "MacBook Air · M4 · 24 GB", 10, bold=True)
    label(53, 30.0, "GPU + ANE clients  ·  two local shards", 8.3)
    box(53, 17.7, 44, 9.2, "white", BLUE)
    label(55, 23.1, "Flower coordinator  ·  TCP 8765", 9, BLUE, bold=True)
    label(55, 19.8, "Aggregate · checkpoint · evaluate on GPU", 7.8)
    box(53, 5.2, 44, 9.1, "white", TEAL)
    label(55, 10.7, "MLflow tracking  ·  TCP 5050", 9, TEAL, bold=True)
    label(55, 7.4, "Client metrics · mactop · run artifacts", 7.8)
    label(36.1, 38.3, "Tailscale", 9, bold=True)
    for y in [30, 12]:
        ax.plot([35, 40, 40], [y, y, 22.3], color=BLUE, lw=1.4)
        ax.plot([35, 44, 44], [y - 2.4, y - 2.4, 9.6], color=TEAL, lw=1.3, ls=":")
    ax.annotate(
        "",
        xy=(53, 22.3),
        xytext=(40, 22.3),
        arrowprops={"arrowstyle": "<->", "color": BLUE, "lw": 1.5},
    )
    ax.annotate(
        "",
        xy=(53, 9.6),
        xytext=(44, 9.6),
        arrowprops={"arrowstyle": "->", "color": TEAL, "linestyle": ":", "lw": 1.6},
    )
    save(fig, "training-setup")


def architecture():
    """Functional view from Apple's planar-engine patent, Figs. 2-5, and the ANE guide, ch. 20-21."""
    fig = plt.figure(figsize=(7.4, 2.35))
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set(xlim=(0, 110), ylim=(0, 32))
    ax.axis("off")
    ink = "#193145"

    def tile(x, y, w, h, label, *, accent=False):
        color = TEAL if accent else "#697f90"
        ax.add_patch(
            FancyBboxPatch(
                (x, y),
                w,
                h,
                boxstyle="round,pad=.08,rounding_size=.45",
                facecolor="#e3f2ee" if accent else "#edf2f6",
                edgecolor=color,
                linewidth=0.85,
                zorder=2,
            )
        )
        ax.text(
            x + w / 2,
            y + h / 2,
            label,
            ha="center",
            va="center",
            color=ink,
            fontsize=8.4,
            linespacing=1.13,
            zorder=3,
        )

    def arrow(start, end, *, both=False):
        ax.annotate(
            "",
            xy=end,
            xytext=start,
            arrowprops={
                "arrowstyle": "<->" if both else "->",
                "color": "#415b6b",
                "lw": 1,
                "shrinkA": 0,
                "shrinkB": 0,
                "mutation_scale": 8,
            },
        )

    ax.text(0.8, 31, "(a)  Apple Silicon", fontsize=10, weight="bold", va="top", color=ink)
    ax.text(
        32.7, 31, "(b)  Inside the Neural Engine", fontsize=10, weight="bold", va="top", color=ink
    )
    ax.add_patch(
        FancyBboxPatch(
            (32.3, 0.6),
            76.8,
            25.9,
            boxstyle="round,pad=.18,rounding_size=.6",
            facecolor="#f8fbfa",
            edgecolor=TEAL,
            lw=0.9,
        )
    )
    for x, name in [(1, "CPU"), (11, "GPU"), (21, "ANE")]:
        tile(x, 18.4, 8, 5.8, name, accent=name == "ANE")
        arrow((x + 4, 18.2), (x + 4, 12.5), both=True)
    tile(1, 8.8, 28, 3.6, "SoC interconnect")
    arrow((15, 8.6), (15, 5.8), both=True)
    tile(1, 1.0, 28, 4.6, "Shared unified DRAM")
    ax.plot([29.2, 32.2], [24.1, 26.5], color=TEAL, ls=":", lw=0.9)
    ax.plot([29.2, 32.2], [18.4, 0.8], color=TEAL, ls=":", lw=0.9)
    tile(34, 17.8, 15.0, 5.5, "Activation tiles\ninput buffer")
    tile(34, 8.4, 15.0, 5.5, "Weight tiles\nkernel extract")
    tile(54.8, 11.9, 16.1, 7.9, "Arithmetic lanes\nparallel fp16\nmultiply-adds", accent=True)
    tile(77.0, 11.9, 13.3, 7.9, "Wide\naccumulator\npartial sums", accent=True)
    tile(95.4, 11.9, 12.2, 7.9, "Postprocess\nactivation\n& write-out")
    arrow((49.1, 20.6), (54.7, 17.6))
    arrow((49.1, 11.2), (54.7, 14.0))
    arrow((71.1, 15.8), (76.9, 15.8))
    arrow((90.5, 15.8), (95.3, 15.8))
    ax.plot([83.6, 83.6, 63], [20.0, 23.4, 23.4], color="#415b6b", lw=0.95)
    arrow((63, 23.4), (63, 20))
    ax.text(73.1, 24.3, "partial-sum feedback", ha="center", fontsize=7.2, color=GREY)
    tile(34, 1.7, 33, 4.3, "DMA / on-chip SRAM")
    arrow((41.5, 6.1), (41.5, 8.2))
    ax.plot([35.6, 33.1, 33.1, 34], [6.0, 6.6, 20.4, 20.4], color="#415b6b", lw=0.85)
    tile(73.4, 1.7, 34.2, 4.3, "Planar ALUs: add, multiply, compare")
    arrow((67.2, 3.9), (73.2, 3.9), both=True)
    ax.plot([101.5, 101.5, 57], [11.7, 7.4, 7.4], color="#415b6b", lw=0.95)
    arrow((57, 7.4), (57, 6.15))
    ax.text(80, 8.1, "output write-back", ha="center", fontsize=7.2, color=GREY)
    save(fig, "ane-architecture")


def client_time_budget():
    """Per-client phase accounting from round timers. The gaps are differences of durations."""
    fig, axes = plt.subplots(1, 3, figsize=(7.4, 2.64))
    fig.subplots_adjust(left=0.087, right=0.989, bottom=0.26, top=0.82, wspace=0.42)
    colors = [BLUE, "#c8d8eb", "#dcad68", "#d8dbdb"]
    legend = ["Local compute", "Gap to slowest", "Collect / transfer tail", "Outside barrier"]
    clients = [
        ("m1-air-gpu", "M1 GPU"),
        ("m4-air-gpu", "Air GPU"),
        ("m4-pro-gpu", "Pro GPU"),
        ("m4-air-ane", "Air ANE"),
        ("m4-pro-ane", "Pro ANE"),
    ]
    for ax, name, wall, title in [
        (axes[0], GPU, 2939, "(a)  Three GPUs · 25 rounds"),
        (axes[1], SPLIT, 2745, "(b)  Split · 25 rounds"),
        (axes[2], LONG, 11311, "(c)  Split · 80 rounds"),
    ]:
        rounds = rows(name, "rounds.jsonl")
        critical = sum(max(c["compute_s"] for c in r["clients"].values()) for r in rounds)
        barrier = sum(r["barrier_s"] for r in rounds)
        labels = []
        for client, label in clients:
            if client not in rounds[0]["clients"]:
                continue
            compute = sum(r["clients"][client]["compute_s"] for r in rounds)
            left = 0
            y = len(labels)
            for color, duration in zip(
                colors,
                [compute, critical - compute, barrier - critical, wall - barrier],
                strict=True,
            ):
                width = 100 * duration / wall
                ax.barh(
                    y, width, left=left, height=0.68, color=color, edgecolor="white", linewidth=0.4
                )
                left += width
            ax.text(
                100 * compute / wall / 2,
                y,
                f"{100 * compute / wall:.0f}%",
                color="white",
                fontsize=8,
                weight="bold",
                ha="center",
                va="center",
            )
            ax.text(
                50 * (critical + barrier) / wall,
                y,
                f"{100 * (barrier - critical) / wall:.0f}%",
                fontsize=7.0,
                ha="center",
                va="center",
                color="#46321e",
            )
            labels.append(label)
        ax.set(
            yticks=range(len(labels)),
            yticklabels=labels,
            xlim=(0, 100),
            xticks=[0, 50, 100],
            ylim=(len(clients) - 0.5, -0.5),
            xlabel="Session wall time (%)",
        )
        ax.set_title(title, loc="left", weight="bold", fontsize=8.8)
        ax.tick_params(axis="both", length=0, labelsize=8)
        ax.spines[["left", "bottom"]].set_visible(False)
    fig.legend(
        [Rectangle((0, 0), 1, 1, facecolor=c) for c in colors],
        legend,
        loc="lower center",
        bbox_to_anchor=(0.5, 0),
        ncol=4,
        columnspacing=1.15,
        handlelength=1.2,
    )
    save(fig, "client-time-budgets")


def critical_path():
    rr = rows(GPU, "rounds.jsonl")
    wall = 2939.0
    compute = sum(r["clients"]["m1-air-gpu"]["compute_s"] for r in rr)
    tail = sum(r["barrier_s"] for r in rr) - compute
    join = rr[0]["hello_s"]
    other = wall - join - compute - tail
    fig, ax = plt.subplots(figsize=(7.15, 0.72))
    left = 0.0
    for value, color in [(join, GOLD), (compute, BLUE), (tail, TEAL), (other, GREY)]:
        ax.barh(0, value / 60, left=left / 60, color=color, height=0.5, edgecolor="white")
        left += value
    ax.text(join / 120, 0, "Join", ha="center", va="center", color="white", fontsize=8)
    ax.text(
        (join + compute / 2) / 60,
        0,
        f"M1 local compute  ·  {compute / 60:.1f} min",
        ha="center",
        va="center",
        color="white",
        fontsize=9,
    )
    ax.text(
        (join + compute + tail / 2) / 60,
        0,
        f"Tail  {tail / 60:.1f}",
        ha="center",
        va="center",
        color="white",
        fontsize=8,
    )
    ax.set(
        xlim=(0, wall / 60),
        yticks=[],
        xticks=[0, 10, 20, 30, 40, wall / 60],
        xticklabels=["0", "10", "20", "30", "40", "49 min"],
    )
    ax.spines[["left", "bottom"]].set_visible(False)
    ax.tick_params(length=0)
    save(fig, "critical-path")


def placement():
    fig, ax = plt.subplots(figsize=(7.1, 1.85))
    ax.set(xlim=(0, 100), ylim=(0, 25))
    ax.axis("off")
    cells = [
        (19, 14, "Embedding"),
        (34, 23, "Blocks 0 to 26"),
        (58, 17, "Block 27"),
        (76, 23, "Head, loss, AdamW"),
    ]
    for x, w, title in cells:
        ax.text(x + w / 2, 23, title, ha="center", va="center", weight="bold", fontsize=9)
    for y, title, engines in [
        (16.5, "GPU", ["GPU"] * 4),
        (9.7, "Suffix (1 block)", ["GPU", "GPU", "ANE", "GPU"]),
        (2.9, "28-block ANE", ["GPU", "ANE", "ANE", "GPU"]),
    ]:
        ax.text(0.4, y, title, va="center", weight="bold", fontsize=8.6)
        for (x, w, _), engine in zip(cells, engines, strict=True):
            c = BLUE if engine == "GPU" else TEAL
            ax.add_patch(
                FancyBboxPatch(
                    (x, y - 2.35),
                    w,
                    4.7,
                    boxstyle="round,pad=.1,rounding_size=.6",
                    facecolor="#e5edf8" if engine == "GPU" else "#d9eee8",
                    edgecolor=c,
                    linewidth=0.7,
                )
            )
            ax.text(x + w / 2, y, engine, ha="center", va="center", color=c, fontsize=8.6)
    save(fig, "placement")


def power_and_parity():
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.15, 2.16), layout="constrained")
    for name, date, c, label in [
        ("gpu", "2026-11-10T01-09-44", BLUE, "GPU"),
        ("gpu_ane", "2026-11-10T02-03-55", TEAL, "One-block suffix"),
    ]:
        rr = rows(f"M4_16GB/{name}/{date}", "prometheus.jsonl")
        elapsed = np.array([r["t"] - rr[0]["t"] for r in rr])
        watts = np.array([r["gpu"] for r in rr])
        bins = (elapsed // 60).astype(int)
        a.plot(
            [elapsed[bins == i].mean() / 60 for i in np.unique(bins)],
            [watts[bins == i].mean() for i in np.unique(bins)],
            label=label,
            color=c,
            lw=1.5,
        )
    panel(a, "(a)  GPU rail across each complete run")
    a.set(xlabel="Elapsed time (min)", ylabel="Power (W)", ylim=(0, 17.5))
    a.legend(loc="lower center", ncol=2, handlelength=1.2, columnspacing=0.8)
    path = EVIDENCE / "ane-only-training-2026-11-30/phase2/criterion2_compare.json"
    windows = json.loads(path.read_text())["windows"]
    b.bar(np.arange(10, 301, 10), [100 * w["rel_diff"] for w in windows], width=7.8, color=TEAL)
    b.axhline(1.0, color=RED, ls="--", lw=1)
    b.text(292, 0.95, "1% criterion", ha="right", va="top", fontsize=8, color=RED)
    panel(b, "(b)  28-block ANE versus GPU warmup")
    b.set(xlabel="Local step (10-step windows)", ylabel="Loss difference (%)", ylim=(0, 1.08))
    save(fig, "power-and-parity")


def quality():
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.15, 2.37), layout="constrained")
    for name, color, mark, label in [
        (GPU, BLUE, "o", "GPU"),
        (SPLIT, TEAL, "s", "Split"),
        (ANE, GOLD, "^", "28-block ANE"),
        (SUFFIX, RED, "D", "Suffix"),
    ]:
        rr = [
            r
            for r in rows(name, "evaluations.jsonl")
            if r["batches"] == SUBSET_BATCHES and r["version"] > 0
        ]
        a.plot(
            [r["version"] for r in rr],
            [r["perplexity"] for r in rr],
            marker=mark,
            ms=3.5,
            color=color,
            label=label,
        )
    panel(a, "(a)  Validation during federation")
    a.set(
        xlabel="Committed round",
        ylabel="Subset perplexity",
        xticks=[5, 10, 15, 20, 25],
        ylim=(23, 32.4),
    )
    a.legend(ncol=2, handlelength=1, columnspacing=0.8, loc="upper right")
    names = [
        "packed-local-4096-2026-11-30",
        GPU,
        "packed-local-4096-tokens-2026-11-30",
        "packed-local-4096-air-shard-2026-11-30",
    ]
    labels = ["Union · 800", "FedAvg · 3 by 800", "Union · 2,400", "One shard · 800"]
    for i, name in enumerate(names):
        value = next(
            r["perplexity"] for r in rows(name, "evaluations.jsonl") if r["split"] == "test"
        )
        b.plot([23.5, value], [i, i], c="#b4c5d5", lw=1)
        b.plot(value, i, "o", color=TEAL if i == 1 else BLUE, ms=5)
        b.text(value + 0.14, i, f"{value:.2f}", va="center", fontsize=8)
    b.set(
        yticks=range(4),
        yticklabels=labels,
        xlabel="Full test perplexity",
        xlim=(23.4, 28.7),
        ylim=(3.65, -0.65),
    )
    panel(b, "(b)  Centralized controls and FedAvg")
    save(fig, "quality")


def timing():
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.15, 2.42), layout="constrained")
    for ax, name, title in [
        (a, GPU, "(a)  Three GPU clients · 4,096 lines"),
        (b, LONG, "(b)  Five clients · 12,288 lines"),
    ]:
        rr = rows(name, "rounds.jsonl")
        rounds = [r["version"] for r in rr]
        for key, color, style, label in [
            ("m1-air-gpu", RED, "-", "M1 Air"),
            ("m4-air-gpu", BLUE, "-", "M4 Air"),
            ("m4-pro-gpu", TEAL, "--", "MacBook Pro"),
        ]:
            ax.plot(
                rounds,
                [r["clients"][key]["compute_s"] for r in rr],
                color=color,
                ls=style,
                lw=1.1,
                label=label,
            )
        panel(ax, title)
        ax.set(xlabel="Committed round", ylim=(0, 205), xlim=(1, rounds[-1]))
    a.set_ylabel("GPU client compute (s)")
    a.legend(loc="upper left", ncol=2, fontsize=7, handlelength=1.2, columnspacing=0.7)
    save(fig, "round-times")


CLIENT_STYLES = [
    ("m4-air-gpu", "Air GPU", BLUE, "-"),
    ("m4-pro-gpu", "Pro GPU", "#496981", "--"),
    ("m1-air-gpu", "M1 GPU", RED, "-"),
    ("m4-air-ane", "Air ANE", TEAL, "-"),
    ("m4-pro-ane", "Pro ANE", GOLD, "--"),
]
HOST_LABELS = ["M4 Air", "M4 Pro", "M1 Air"]
HOST_COLORS = [BLUE, TEAL, RED]


def loss_panel(ax, run, title, clients, *, legend_loc="upper right"):
    rounds = rows(run, "rounds.jsonl")
    for client, label, color, linestyle in clients:
        ax.plot(
            [r["version"] for r in rounds],
            [r["clients"][client]["loss"] for r in rounds],
            color=color,
            ls=linestyle,
            linewidth=0.85,
            label=label,
        )
    panel(ax, title)
    ax.set(xlabel="Round", ylabel="Train loss")
    ax.legend(loc=legend_loc, ncol=2, fontsize=6.5, columnspacing=0.7, handlelength=1.3)


def latency_panel(ax):
    keys = [key for key, *_ in CLIENT_STYLES]
    for i, key in enumerate(keys):
        for run, offset, color in [(GPU, -0.12, BLUE), (LONG, 0.12, TEAL)]:
            rr = rows(run, "rounds.jsonl")
            times = [
                c["compute_s"] / c.get("local_steps", 32)
                for r in rr
                if (c := r["clients"].get(key)) is not None
            ]
            if not times:
                continue
            low, center, high = np.percentile(times, [10, 50, 90])
            ax.hlines(i + offset, low, high, color=color, linewidth=0.9)
            ax.plot(center, i + offset, "o", ms=2.8, color=color)
    ax.set(
        yticks=range(len(keys)),
        yticklabels=[s[1] for s in CLIENT_STYLES],
        ylim=(len(keys) - 0.5, -0.5),
        xlabel="Seconds per step",
        xlim=(0, 4.5),
        xticks=[0, 2, 4],
    )
    for color, label in [(BLUE, "GPU cohort"), (TEAL, "Final split")]:
        ax.plot([], [], "o-", color=color, ms=2.5, lw=0.8, label=label)
    ax.legend(loc="lower right", fontsize=6.1, handlelength=1, labelspacing=0.3)
    panel(ax, "(b)  Step latency")


def telemetry():
    fig, (energy, latency, gpu, ane) = plt.subplots(
        1,
        4,
        figsize=(7.44, 2.24),
        layout="constrained",
        gridspec_kw={"width_ratios": [1.1, 1.25, 0.93, 0.95]},
    )
    for i, (run, suffixes, label) in enumerate(
        [
            (GPU, ["m4-air", "m4-pro", None], "GPU\n25 rd"),
            (SPLIT, ["m4-air-ane", "m4-pro-gpu", None], "Split\n25 rd"),
            (ANE, ["m4-air-ane", "m4-pro-ane", "m1-air-ane"], "ANE\n25 rd"),
            (LONG, ["m4-air-ane", None, "m1-air-gpu"], "Split\n80 rd"),
        ]
    ):
        for j, (suffix, color) in enumerate(zip(suffixes, HOST_COLORS, strict=True)):
            x = i + (j - 1) * 0.24
            if suffix is None:
                energy.plot(x, 6, "x", color=color, ms=3.2, mew=0.85)
                continue
            stats = json.loads((EVIDENCE / run / f"system-summary-{suffix}.json").read_text())
            energy.bar(x, stats["energy_total_j"] / 1000, color=color, width=0.22)
        energy.text(
            i,
            -0.09,
            label,
            ha="center",
            va="top",
            fontsize=7,
            transform=energy.get_xaxis_transform(),
        )
    energy.set(xticks=[], ylabel="Host energy (kJ)", ylim=(0, 200), yticks=[0, 50, 100, 150, 200])
    panel(energy, "(a)  Energy")
    latency_panel(latency)
    final_rounds = rows(LONG, "rounds.jsonl")
    for ax, name, title, records in [
        (gpu, "sys_gpu_active_pct", "(c)  GPU active", ["m4-air-ane", "m4-pro-ane", "m1-air-gpu"]),
        (ane, "sys_power_ane_w", "(d)  ANE power", ["m4-air-ane", "m4-pro-ane"]),
    ]:
        for key, label, color in zip(
            records, HOST_LABELS[: len(records)], HOST_COLORS[: len(records)], strict=True
        ):
            ax.plot(
                [r["version"] for r in final_rounds],
                [r["clients"][key][name] for r in final_rounds],
                lw=0.85,
                color=color,
                label=label,
            )
        ax.set(xlabel="Round", xticks=[1, 40, 80], xlim=(1, 80))
        panel(ax, title)
    gpu.set(ylabel="Active (%)", ylim=(65, 102), yticks=[70, 80, 90, 100])
    ane.set(ylabel="Power (W)", ylim=(0, 1.2), yticks=[0, 0.5, 1])
    for color, label in zip(HOST_COLORS, HOST_LABELS, strict=True):
        energy.plot([], [], "s", color=color, ms=3, label=label)
    energy.legend(loc="upper left", fontsize=6.1, handlelength=0.9, labelspacing=0.3)
    for ax in (energy, latency, gpu, ane):
        ax.tick_params(labelsize=7)
    save(fig, "training-telemetry")


def long_curve():
    fig = plt.figure(figsize=(7.15, 2.67), layout="constrained")
    grid = fig.add_gridspec(2, 6)
    a, b = fig.add_subplot(grid[0, :3]), fig.add_subplot(grid[0, 3:])
    c, d, e = (fig.add_subplot(grid[1, j : j + 2]) for j in range(0, 6, 2))
    rr = rows(LONG, "rounds.jsonl")
    evals = [
        r
        for r in rows(LONG, "evaluations.jsonl")
        if r["batches"] == SUBSET_BATCHES and r["version"] > 0
    ]
    a.plot([r["version"] for r in evals], [r["perplexity"] for r in evals], "o-", color=BLUE, ms=4)
    panel(a, "(a)  Validation after the first ten rounds")
    a.set(
        xlabel="Committed round",
        ylabel="Subset perplexity",
        ylim=(22.9, 26.5),
        xticks=[10, 30, 50, 70],
    )
    a.annotate("23.29", (10, evals[0]["perplexity"]), xytext=(16, 23.1), fontsize=8)
    for key, color, label in [("m1-air-gpu", RED, "M1 GPU"), ("m4-air-gpu", BLUE, "M4 Air GPU")]:
        b.plot(
            [r["version"] for r in rr],
            [r["clients"][key]["compute_s"] for r in rr],
            linewidth=1.0,
            color=color,
            label=label,
        )
    panel(b, "(b)  The slowest GPU changes")
    b.set(
        xlabel="Committed round",
        ylabel="Client compute (s)",
        xlim=(1, 80),
        ylim=(0, 200),
        xticks=[1, 20, 40, 60, 80],
    )
    b.legend(loc="lower center", ncol=2, handlelength=1.1, columnspacing=0.8)
    loss_panel(c, GPU, "(c)  Three GPU clients", CLIENT_STYLES[:3])
    loss_panel(d, LONG, "(d)  Final split: five clients", CLIENT_STYLES)
    loss_panel(
        e,
        ANE,
        "(e)  Three ANE clients",
        [
            *CLIENT_STYLES[-2:],
            ("m1-air-ane", "M1 ANE", RED, "-"),
        ],
        legend_loc="center right",
    )
    save(fig, "heterogeneous")


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    setup()
    architecture()
    client_time_budget()
    critical_path()
    placement()
    power_and_parity()
    quality()
    timing()
    long_curve()
    telemetry()
