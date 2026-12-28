#!/usr/bin/env python3
"""Generate publication-grade figures in docs/figures/ from recorded benchmark JSONs."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "benchmarks" / "results"
FIGS = ROOT / "docs" / "figures"

# Clean scientific palette (colorblind-safe)
C_BASE = "#64748b"
C_BASE_INT8 = "#475569"
C_EDGE_FP32 = "#2563eb"
C_EDGE = "#0f766e"
C_ACCENT = "#d97706"
C_RED = "#dc2626"
C_BG = "#ffffff"
C_PANEL = "#f8fafc"
C_BORDER = "#cbd5e1"
C_TEXT = "#0f172a"
C_MUTED = "#475569"


def _style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titlesize": 11.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "axes.edgecolor": C_BORDER,
            "axes.linewidth": 0.9,
            "figure.facecolor": C_BG,
            "axes.facecolor": C_PANEL,
            "grid.color": "#e2e8f0",
            "grid.linewidth": 0.8,
            "axes.grid": True,
            "axes.axisbelow": True,
        }
    )


def fig_architecture() -> None:
    fig, ax = plt.subplots(figsize=(13.2, 6.2), dpi=200)
    ax.set_xlim(0, 13.2)
    ax.set_ylim(0, 6.2)
    ax.axis("off")

    ax.text(
        6.6, 5.82,
        "WaveFormer-Base (Original Paper)  vs  WaveFormer-Edge (Raspberry Pi 5 INT8)",
        ha="center", va="center", fontsize=14, fontweight="bold", color=C_TEXT,
    )
    ax.text(
        6.6, 5.45,
        "Chen et al. (arXiv:2506.11168v3) adapted to 8-ch 200 Hz raw Myo sEMG — 5.78x fewer params · 11.62x fewer MACs · 4.28x smaller INT8 ONNX",
        ha="center", va="center", fontsize=9.8, color=C_MUTED,
    )

    def draw_row(y: float, title: str, color: str, bg: str, blocks: list[tuple[str, str]], summary: str) -> None:
        # Outer lane
        lane = mpatches.FancyBboxPatch(
            (0.25, y - 0.15), 12.7, 2.05,
            boxstyle="round,pad=0.06,rounding_size=0.14",
            facecolor=bg, edgecolor=color, linewidth=1.5,
        )
        ax.add_patch(lane)
        ax.text(0.48, y + 1.66, title, fontsize=10.8, fontweight="bold", color=color, va="center")
        ax.text(12.72, y + 1.66, summary, fontsize=9.2, fontweight="bold", color=C_TEXT, va="center", ha="right")

        x = 0.50
        bw = 1.82
        gap = 0.27
        for i, (btitle, bsub) in enumerate(blocks):
            box = mpatches.FancyBboxPatch(
                (x, y + 0.16), bw, 1.18,
                boxstyle="round,pad=0.03,rounding_size=0.09",
                facecolor="#ffffff", edgecolor=color, linewidth=1.15,
            )
            ax.add_patch(box)
            ax.text(x + bw / 2, y + 0.96, btitle, ha="center", va="center", fontsize=9.2, fontweight="bold", color=C_TEXT)
            ax.text(x + bw / 2, y + 0.49, bsub, ha="center", va="center", fontsize=7.9, color=C_MUTED)
            if i < len(blocks) - 1:
                ax.annotate(
                    "", xy=(x + bw + gap - 0.02, y + 0.75), xytext=(x + bw + 0.02, y + 0.75),
                    arrowprops=dict(arrowstyle="-|>", color=color, lw=1.4, mutation_scale=12),
                )
            x += bw + gap

    base_blocks = [
        ("Raw Input", "(1, 8, 200)\n1.0 s window\nDC rm, /128"),
        ("PatchEmbed", "Conv (1x20)\n8 x 10 = 80 tok\nD = 256"),
        ("WTConv2d (L=3)", "3-level Haar\n3x3 dw + scales\n107.3K params"),
        ("Pos + [CLS]", "2D y-emb + sin/cos\n+ [CLS] token\n81 tokens"),
        ("RoPE Transformer", "6 blocks · 8 heads\nMLP ratio 2.0\n3.16M params"),
        ("Linear Head", "fc_norm -> (6)\nFP32 .pt 39.5 MB\nINT8 ONNX 4.10 MB"),
    ]
    edge_blocks = [
        ("Raw + Rest Gate", "(1, 8, 100)\n0.5 s + 160 ms tail\n66.5% skip"),
        ("PatchEmbed", "Conv (1x20)\n8 x 5 = 40 tok\nD = 128"),
        ("Folded WTConv2d", "2-level Haar (FP32)\nscales folded\n32.1K params"),
        ("Frozen Pos + [CLS]", "Static pos_2d &\nRoPE cos/sin\n41 tokens"),
        ("RoPE Transformer", "4 blocks · 4 heads\nQInt8 MatMul/Gemm\n529.9K params"),
        ("Dual Output", "logits (6) + emb (128)\n160-d proto calib\nINT8 ONNX 0.96 MB"),
    ]

    draw_row(
        3.10, "WaveFormer-Base  (Original Config · 25% EPN-612)", C_BASE, "#f1f5f9",
        base_blocks, "3,281,158 params  ·  281.53 MMACs",
    )
    draw_row(
        0.55, "WaveFormer-Edge  (Small-Compact · 100% EPN-612 + ±1 Pod Roll)", C_EDGE, "#ecfdf5",
        edge_blocks, "567,366 params  ·  24.23 MMACs  (Fits 2 MB L3)",
    )

    # Downward annotation badges
    deltas = [
        (1.41, "−50% window lag\n+ tail gate"),
        (3.50, "−50% width\n−50% tokens"),
        (5.59, "−1 WT level\nscale folding"),
        (7.68, "static graph\nno Range/Cos/Sin"),
        (9.77, "−2 layers, −4 heads\nQInt8 dense ops"),
        (11.86, "4.28x smaller\nzero torch/scipy"),
    ]
    for cx, txt in deltas:
        ax.text(
            cx, 2.75, txt, ha="center", va="center", fontsize=7.6, fontweight="bold",
            color=C_ACCENT,
            bbox=dict(boxstyle="round,pad=0.22", facecolor="#fffbeb", edgecolor="#f59e0b", lw=0.9),
        )

    fig.tight_layout(pad=0.35)
    fig.savefig(FIGS / "architecture_comparison.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def fig_pareto_accuracy_latency() -> None:
    rep = json.loads((RESULTS / "epn612_online_benchmark.json").read_text(encoding="utf-8"))
    models = rep["models"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.9), dpi=200)

    # Panel A: Model size vs Online Streaming Macro-F1 (Calibrated & Zero-Shot)
    entries = [
        ("Base INT8\n(W=200, 10 Hz)", "Base ONNX INT8 (W=200)", "cadence_10hz", C_BASE_INT8, "o", (10, -22)),
        ("Base FP32\n(W=200, 10 Hz)", "Base ONNX FP32 (W=200)", "cadence_10hz", C_BASE, "s", (10, -10)),
        ("Edge FP32\n(W=100, 10 Hz)", "P2 Small-Compact ONNX FP32 (W=100)", "cadence_10hz", C_EDGE_FP32, "^", (10, -6)),
        ("Edge INT8\n(W=100, 10 Hz)", "P2 Small-Compact ONNX INT8 (W=100)", "cadence_10hz", C_EDGE, "D", (12, -2)),
        ("Edge INT8\n(W=100, 20 Hz)", "P2 Small-Compact ONNX INT8 (W=100)", "cadence_20hz", C_ACCENT, "*", (12, -32)),
    ]
    for label, key, cad, color, marker, (dx, dy) in entries:
        size_mb = models[key]["edge"]["file_mb"]
        cal_f1 = models[key][cad]["calibrated_canonical"]["macro_f1"] * 100
        zs_f1 = models[key][cad]["zero_shot"]["macro_f1"] * 100
        ax1.scatter(size_mb, cal_f1, s=(155 if marker == "*" else 95), color=color, marker=marker, zorder=5, edgecolor="white", linewidth=0.9)
        ax1.scatter(size_mb, zs_f1, s=42, color=color, marker=marker, alpha=0.35, zorder=4)
        ax1.annotate(
            f"{label}\n({cal_f1:.1f}%)",
            (size_mb, cal_f1), xytext=(dx, dy), textcoords="offset points",
            fontsize=7.6, color=C_TEXT, fontweight="bold" if "Edge INT8" in label else "normal",
            arrowprops=dict(arrowstyle="-", color=C_BORDER, lw=0.7) if "20 Hz" in label else None,
        )

    ax1.axvline(2.0, color=C_RED, linestyle="--", linewidth=1.1, alpha=0.75)
    ax1.text(2.12, 65.85, "Pi 5 L3 cache\n(2 MB)", fontsize=7.6, color=C_RED, va="bottom")
    ax1.set_xscale("log")
    ax1.set_xlim(0.75, 25)
    ax1.set_ylim(65.0, 73.5)
    ax1.set_xticks([1, 2, 4, 8, 16])
    ax1.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax1.set_xlabel("ONNX Model Size (MB, log scale)")
    ax1.set_ylabel("Unseen-Subject Streaming Macro-F1 (%)")
    ax1.set_title("(a) Footprint vs Online Streaming Macro-F1 (8 Unseen Subjects)")
    ax1.text(
        0.03, 0.04, "Solid: 6-class calibrated  ·  Faded: zero-shot raw logits",
        transform=ax1.transAxes, fontsize=7.6, color=C_MUTED,
    )

    # Panel B: Onset / Offset Latency & Missed Releases
    labels = ["Base INT8\n(W=200, 10 Hz)", "Edge INT8\n(W=100, 10 Hz)", "Edge INT8\n(W=100, 20 Hz)"]
    keys_cads = [
        ("Base ONNX INT8 (W=200)", "cadence_10hz"),
        ("P2 Small-Compact ONNX INT8 (W=100)", "cadence_10hz"),
        ("P2 Small-Compact ONNX INT8 (W=100)", "cadence_20hz"),
    ]
    onsets = [models[k][c]["calibrated_canonical"]["onset_median_ms"] for k, c in keys_cads]
    offsets = [models[k][c]["calibrated_canonical"]["offset_median_ms"] for k, c in keys_cads]
    missed = [models[k][c]["calibrated_canonical"]["missed_offsets"] for k, c in keys_cads]

    x = np.arange(len(labels))
    w = 0.36
    b1 = ax2.bar(x - w / 2 - 0.02, onsets, width=w, color=C_EDGE_FP32, label="Onset Median (ms)", edgecolor="white")
    b2 = ax2.bar(x + w / 2 + 0.02, offsets, width=w, color=C_EDGE, label="Release/Offset Median (ms)", edgecolor="white")
    for bar, val in zip(b1, onsets):
        ax2.text(bar.get_x() + bar.get_width() / 2, val + 14, f"{val:.0f} ms", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color=C_TEXT)
    for bar, val, miss in zip(b2, offsets, missed):
        ax2.text(bar.get_x() + bar.get_width() / 2, val + 14, f"{val:.0f} ms\n({miss} miss)", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color=C_TEXT)

    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=8.8)
    ax2.set_ylim(0, 860)
    ax2.set_ylabel("Median Reaction Latency (ms)")
    ax2.set_title("(b) Gesture Onset & Release Responsiveness (384 Trials)")
    ax2.legend(loc="upper right", fontsize=8.5, frameon=True, facecolor="white", edgecolor=C_BORDER)

    fig.tight_layout(pad=1.2)
    fig.savefig(FIGS / "pareto_accuracy_latency.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def fig_rpi5_latency() -> None:
    pi = json.loads((RESULTS / "rpi5_hardware_benchmark.json").read_text(encoding="utf-8"))
    th = pi["offline_benchmark_by_threads"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.7), dpi=200)

    # Panel A: Pi 5 Cortex-A76 Latency across thread counts
    threads = ["1", "2", "4"]
    active = [th[t]["active_mean_ms"] for t in threads]
    mixed = [th[t]["mixed_mean_ms"] for t in threads]
    x = np.arange(len(threads))
    w = 0.34
    b1 = ax1.bar(x - w / 2, active, width=w, color=C_EDGE_FP32, label="Active ONNX Backbone (mean)", edgecolor="white")
    b2 = ax1.bar(x + w / 2, mixed, width=w, color=C_EDGE, label="Mixed Online (66.5% Rest Skip)", edgecolor="white")
    for bar, val in zip(b1, active):
        ax1.text(bar.get_x() + bar.get_width() / 2, val + 0.14, f"{val:.2f} ms", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    for bar, val in zip(b2, mixed):
        ax1.text(bar.get_x() + bar.get_width() / 2, val + 0.14, f"{val:.2f} ms", ha="center", va="bottom", fontsize=8.5, fontweight="bold")

    ax1.axhline(6.75, color=C_RED, linestyle="--", linewidth=1.3, label="Paper Ref: Base INT8 on Intel x86 (6.75 ms)")
    ax1.set_xticks(x)
    ax1.set_xticklabels([f"{t} thread{'s' if t != '1' else ''}" for t in threads])
    ax1.set_ylim(0, 8.2)
    ax1.set_ylabel("Per-Window Inference Latency (ms)")
    ax1.set_title("(a) Measured Raspberry Pi 5 Latency (Cortex-A76 @ 2.4 GHz)")
    ax1.legend(loc="upper right", fontsize=8.2, frameon=True, facecolor="white", edgecolor=C_BORDER)
    ax1.text(
        0.02, 0.80,
        f"Process RSS: {th['4']['rss_mb']:.1f} MB\nZero PyTorch · Zero SciPy",
        transform=ax1.transAxes, fontsize=8.0, color=C_TEXT,
        bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor=C_BORDER),
    )

    # Panel B: Per-module MACs breakdown (exact analytical counts)
    cats = ["Dense Linear\n(QKV + Proj + MLP)", "Attention\n(Q·Kᵀ + A·V)", "PatchEmbed +\nWTConv2d Conv", "Haar DWT/IDWT\n(2×2 Filters)"]
    base_mmacs = [254.81, 20.16, 6.34, 0.23]
    edge_mmacs = [21.50, 1.72, 0.95, 0.07]
    xc = np.arange(len(cats))
    b3 = ax2.bar(xc - w / 2, base_mmacs, width=w, color=C_BASE, label="WaveFormer-Base (281.53 MMACs)", edgecolor="white")
    b4 = ax2.bar(xc + w / 2, edge_mmacs, width=w, color=C_EDGE, label="WaveFormer-Edge (24.23 MMACs)", edgecolor="white")
    ax2.set_yscale("log")
    ax2.set_ylim(0.03, 700)
    for bar, val in zip(b3, base_mmacs):
        fmt = f"{val:.2f}" if val < 1.0 else f"{val:.1f}"
        ax2.text(bar.get_x() + bar.get_width() / 2, val * 1.18, fmt, ha="center", va="bottom", fontsize=7.5, color=C_MUTED)
    for bar, val in zip(b4, edge_mmacs):
        ax2.text(bar.get_x() + bar.get_width() / 2, val * 1.18, f"{val:.2f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color=C_EDGE)
    ax2.set_xticks(xc)
    ax2.set_xticklabels(cats, fontsize=8.2)
    ax2.set_ylabel("MACs per Window (Millions, log scale)")
    ax2.set_title("(b) Exact Compute Reduction by Module (11.62× Fewer MACs)")
    ax2.legend(loc="upper right", fontsize=8.2, frameon=True, facecolor="white", edgecolor=C_BORDER)

    fig.tight_layout(pad=1.2)
    fig.savefig(FIGS / "rpi5_latency_breakdown.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    _style()
    FIGS.mkdir(parents=True, exist_ok=True)
    fig_architecture()
    fig_pareto_accuracy_latency()
    fig_rpi5_latency()
    print(f"Generated 3 figures in {FIGS}")


if __name__ == "__main__":
    main()
