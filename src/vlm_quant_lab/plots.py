"""Publication-grade benchmark visualization helpers for vlm-quant-lab."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

METHOD_LABELS = {
    "fp32": "FP32 (Baseline)",
    "fp16": "FP16",
    "int8_pertensor_naive": "INT8 Per-Tensor",
    "int8_perchannel_weight": "INT8 Per-Channel",
    "mixed_precision_sensitivity": "INT8/FP16 Mixed",
    "int4_pertensor_naive": "INT4 Per-Tensor",
    "int4_mixed_sensitivity": "INT4/FP16 Mixed",
}
METHOD_COLORS = {
    "fp32": "#334155",
    "fp16": "#0ea5e9",
    "int8_pertensor_naive": "#f97316",
    "int8_perchannel_weight": "#f59e0b",
    "mixed_precision_sensitivity": "#10b981",
    "int4_pertensor_naive": "#ef4444",
    "int4_mixed_sensitivity": "#8b5cf6",
}


def _short_layer_name(name: str) -> str:
    return (
        name.replace("vilt.encoder.layer.", "L")
        .replace(".attention.attention.", ".attn.")
        .replace(".attention.output.", ".ao.")
        .replace(".intermediate.", ".mlp.")
        .replace(".output.", ".out.")
        .replace("classifier.", "cls.")
        .replace("blocks.", "B")
    )


def plot_pareto_frontier(report: Dict[str, Any], out_path: Path) -> None:
    """Plot VQA accuracy vs. effective weight footprint across quantization recipes."""
    fig, ax = plt.subplots(figsize=(9.8, 5.6))
    methods = report["methods"]
    fp32_acc = methods["fp32"]["overall_accuracy"] * 100.0
    xs = [m["effective_size_mb"] for m in methods.values()]
    ys = [m["overall_accuracy"] * 100.0 for m in methods.values()]

    ax.axhline(
        fp32_acc - 1.5,
        color="#94a3b8",
        linestyle="--",
        linewidth=1.2,
        label="FP32 - 1.5 pp gate",
    )

    # Custom non-overlapping callout offsets per method (in display points).
    offsets = {
        "fp32": (0, -28, "center"),
        "fp16": (0, 22, "center"),
        "int8_pertensor_naive": (-14, 24, "right"),
        "int8_perchannel_weight": (16, 40, "center"),
        "mixed_precision_sensitivity": (-6, -34, "center"),
        "int4_pertensor_naive": (-12, 18, "right"),
        "int4_mixed_sensitivity": (10, -30, "left"),
    }

    for key, m in methods.items():
        x = m["effective_size_mb"]
        y = m["overall_accuracy"] * 100.0
        comp = m["compression_ratio"]
        color = METHOD_COLORS.get(key, "#64748b")
        is_mixed = key in {"mixed_precision_sensitivity", "int4_mixed_sensitivity"}
        marker = "D" if is_mixed else "o"
        size = 145 if is_mixed else 105
        ax.scatter(
            x,
            y,
            s=size,
            color=color,
            edgecolor="white",
            linewidth=1.5,
            marker=marker,
            zorder=4,
        )
        short = METHOD_LABELS.get(key, key)
        dx, dy, ha = offsets.get(key, (0, 14, "center"))
        ax.annotate(
            f"{short}\n({comp:.2f}x, {y:.1f}%)",
            (x, y),
            textcoords="offset points",
            xytext=(dx, dy),
            ha=ha,
            fontsize=8.0,
            color="#0f172a",
            fontweight="bold" if is_mixed else "normal",
            arrowprops={"arrowstyle": "-", "color": "#cbd5e1", "lw": 0.9},
        )

    # Generous padding on inverted x-axis (large -> small) and y-axis so nothing clips.
    x_span = max(max(xs) - min(xs), 1.0)
    y_span = max(max(ys) - min(ys), 2.5)
    ax.set_xlim(max(xs) + x_span * 0.14, max(0.0, min(xs) - x_span * 0.22))
    ax.set_ylim(min(ys) - y_span * 0.22, max(ys) + y_span * 0.24)
    ax.set_xlabel(
        "Effective Model Footprint (MB)  →  smaller is better",
        fontsize=10,
        fontweight="bold",
    )
    ax.set_ylabel("Overall VQA Accuracy (%)", fontsize=10, fontweight="bold")
    title = (
        f"Quantization Accuracy–Size Tradeoff  •  "
        f"{report['model']} ({report['n_eval']} eval samples)"
    )
    ax.set_title(title, fontsize=11, fontweight="bold", pad=12)
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="lower left", frameon=False, fontsize=8.5)
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def plot_layer_sensitivity(report: Dict[str, Any], out_path: Path, top_n: int = 18) -> None:
    """Plot the top-N most fragile linear layers by activation kurtosis and weight SQNR."""
    profiles = report["layer_profiles"][:top_n]
    protected = set(report["protected_layers"])
    labels = [_short_layer_name(p["name"]) for p in profiles][::-1]
    sqnr = [p["sqnr_pertensor_db"] for p in profiles][::-1]
    kurt = [p["act_kurtosis"] for p in profiles][::-1]
    is_prot = [p["name"] in protected for p in profiles][::-1]

    y = np.arange(len(labels))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 6.2), sharey=True)

    colors_1 = ["#10b981" if p else "#94a3b8" for p in is_prot]
    ax1.barh(y, sqnr, color=colors_1, height=0.72)
    ax1.set_yticks(y)
    ax1.set_yticklabels(labels, fontsize=8.2)
    ax1.set_xlabel(
        "Per-Tensor INT8 Weight SQNR (dB)  ← lower = more fragile",
        fontsize=9,
        fontweight="bold",
    )
    ax1.set_title("Weight Quantization SNR", fontsize=10, fontweight="bold")
    ax1.grid(axis="x", linestyle=":", alpha=0.5)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    colors_2 = ["#0ea5e9" if p else "#cbd5e1" for p in is_prot]
    ax2.barh(y, kurt, color=colors_2, height=0.72)
    ax2.set_xlabel(
        "Input Activation Excess Kurtosis  → higher = outlier heavy",
        fontsize=9,
        fontweight="bold",
    )
    ax2.set_title("Activation Outlier Profile", fontsize=10, fontweight="bold")
    ax2.grid(axis="x", linestyle=":", alpha=0.5)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    sup = (
        f"Top-{len(profiles)} Most Sensitive Linear Layers  •  "
        f"Highlighted = Kept in FP16 ({len(protected)} layers)"
    )
    fig.suptitle(sup, fontsize=11.5, fontweight="bold", y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def plot_slice_breakdown(report: Dict[str, Any], out_path: Path) -> None:
    """Grouped bar chart of accuracy across overall, yes/no, number, and other slices."""
    preferred = (
        "fp32",
        "int8_perchannel_weight",
        "mixed_precision_sensitivity",
        "int4_pertensor_naive",
        "int4_mixed_sensitivity",
    )
    keys = [k for k in preferred if k in report["methods"]]
    slices = [
        ("overall", "Overall"),
        ("yes/no", "Yes / No"),
        ("number", "Counting"),
        ("other", "Other"),
    ]
    x = np.arange(len(slices))
    width = 0.82 / max(len(keys), 1)

    fig, ax = plt.subplots(figsize=(10.2, 5.2))
    for i, key in enumerate(keys):
        m = report["methods"][key]
        vals = [
            m["overall_accuracy"] * 100.0
            if sk == "overall"
            else m["slice_accuracy"].get(sk, 0.0) * 100.0
            for sk, _ in slices
        ]
        offset = (i - (len(keys) - 1) / 2.0) * width
        bars = ax.bar(
            x + offset,
            vals,
            width=width * 0.92,
            color=METHOD_COLORS.get(key, "#64748b"),
            label=METHOD_LABELS.get(key, key),
        )
        for bar, v in zip(bars, vals):
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                v + 0.9,
                f"{v:.1f}",
                ha="center",
                va="bottom",
                fontsize=7.0,
                color="#0f172a",
            )

    ax.set_xticks(x)
    ax.set_xticklabels([label for _, label in slices], fontsize=9.8, fontweight="bold")
    ax.set_ylabel("VQA Accuracy (%)", fontsize=10, fontweight="bold")
    ax.set_ylim(0, min(108.0, max(95.0, ax.get_ylim()[1] + 9.0)))
    ax.set_title(
        f"Accuracy Breakdown by Reasoning Slice  •  {report['model']}",
        fontsize=11,
        fontweight="bold",
        pad=12,
    )
    ax.grid(axis="y", linestyle=":", alpha=0.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.10),
        ncol=len(keys),
        frameon=False,
        fontsize=8.0,
    )
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def generate_all_plots(report: Dict[str, Any], plots_dir: str | Path) -> list[Path]:
    """Generate all three benchmark plots and return their output paths."""
    d = Path(plots_dir)
    d.mkdir(parents=True, exist_ok=True)
    paths = [
        d / "pareto_frontier.png",
        d / "layer_sensitivity.png",
        d / "slice_breakdown.png",
    ]
    plot_pareto_frontier(report, paths[0])
    plot_layer_sensitivity(report, paths[1])
    plot_slice_breakdown(report, paths[2])
    return paths
