"""Generate the paper's figures from outputs/*.json.

Produces (into paper/figures/):
  fig1_reliability.png  - reliability diagrams for all systems (marker size prop. to bin count)
  fig2_comparison.png   - grouped bars: accuracy / macro-F1 / ECE by system
  fig3_scaling.png      - System One macro-F1 and ECE vs backbone size (partial: 0.5B, 7B)

Run:  python paper/make_figures.py
Only needs numpy + matplotlib. Reads the CALIBRATED metrics for trained models.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "outputs"
FIG = Path(__file__).resolve().parent / "figures"
FIG.mkdir(parents=True, exist_ok=True)


def load(path: Path):
    if not path.exists():
        return None
    o = json.loads(path.read_text("utf-8"))
    if "summary" in o:  # frontier
        s = o["summary"]
        return {"metrics": s["metrics"], "bins": s.get("reliability_bins"),
                "latency": s.get("latency_ms_mean"), "cost": s.get("cost_per_1k_usd")}
    if "metrics_calibrated" in o:  # trained (use calibrated)
        return {"metrics": o["metrics_calibrated"], "bins": o.get("reliability_bins_calibrated"),
                "latency": o.get("latency_ms_mean"), "cost": None}
    if "metrics" in o:  # jev
        return {"metrics": o["metrics"], "bins": o.get("reliability_bins"),
                "latency": o.get("latency_ms_mean"), "cost": o.get("cost_per_1k_usd")}
    return None


FILES = {
    "System One 0.5B": OUT / "sysone_qwen2.5-0.5b.json",
    "System One 7B": OUT / "sysone_qwen2.5-7b.json",
    "Encoder (DeBERTa-v3)": OUT / "encoder_deberta-v3-small.json",
    "Jev (reference)": OUT / "jev_typesafe_jev-1.14.json",
    "Frontier (gpt-4o-mini)": OUT / "frontier_openai_gpt-4o-mini.json",
}
DATA = {k: load(v) for k, v in FILES.items()}
DATA = {k: v for k, v in DATA.items() if v is not None}
ORDER = [k for k in FILES if k in DATA]


def fig_reliability():
    n = len(ORDER)
    fig, axes = plt.subplots(2, 3, figsize=(12, 8))
    axes = axes.flatten()
    for ax, name in zip(axes, ORDER):
        d = DATA[name]
        ax.plot([0, 1], [0, 1], "--", color="gray", lw=1, label="perfect")
        bins = [b for b in (d["bins"] or []) if b["count"] > 0 and b["acc"] is not None]
        if bins:
            conf = [b["conf"] for b in bins]
            acc = [b["acc"] for b in bins]
            cnt = [b["count"] for b in bins]
            mx = max(cnt)
            sizes = [25 + 200 * (c / mx) for c in cnt]
            ax.plot(conf, acc, "-", color="#4C78A8", lw=1, alpha=0.5)
            ax.scatter(conf, acc, s=sizes, color="#4C78A8", alpha=0.75, edgecolor="white", linewidth=0.5)
        ece = d["metrics"].get("ece")
        ax.set_title(f"{name}\nECE = {ece:.3f}", fontsize=10)
        ax.set_xlim(0, 1); ax.set_ylim(0, 1)
        ax.set_xlabel("Confidence"); ax.set_ylabel("Accuracy")
        ax.set_aspect("equal", adjustable="box")
    for ax in axes[n:]:
        ax.axis("off")
    fig.suptitle("Reliability diagrams (marker size ∝ bin count; trained models temperature-scaled)",
                 fontsize=12)
    fig.tight_layout()
    fig.savefig(FIG / "fig1_reliability.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def fig_comparison():
    names = ORDER
    acc = [DATA[n]["metrics"]["accuracy"] for n in names]
    f1 = [DATA[n]["metrics"]["macro_f1"] for n in names]
    ece = [DATA[n]["metrics"]["ece"] for n in names]
    x = np.arange(len(names))
    w = 0.27
    fig, ax = plt.subplots(figsize=(11, 5))
    ax.bar(x - w, acc, w, label="Accuracy", color="#4C78A8")
    ax.bar(x, f1, w, label="Macro-F1", color="#72B7B2")
    ax.bar(x + w, ece, w, label="ECE (lower=better)", color="#E45756")
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=18, ha="right", fontsize=9)
    ax.set_ylabel("Score")
    ax.set_title("Accuracy, Macro-F1, and ECE by system")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIG / "fig2_comparison.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def fig_scaling():
    pairs = [("System One 0.5B", 0.5), ("System One 7B", 7.0)]
    pairs = [(n, s) for n, s in pairs if n in DATA]
    if len(pairs) < 2:
        return
    sizes = [s for _, s in pairs]
    f1 = [DATA[n]["metrics"]["macro_f1"] for n, _ in pairs]
    ece = [DATA[n]["metrics"]["ece"] for n, _ in pairs]
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(sizes, f1, "o-", color="#72B7B2", label="Macro-F1")
    ax.plot(sizes, ece, "s-", color="#E45756", label="ECE (calibrated)")
    ax.set_xscale("log")
    ax.set_xticks(sizes)
    ax.set_xticklabels([f"{s:g}B" for s in sizes])
    ax.set_xlabel("Backbone size (parameters, log scale)")
    ax.set_ylabel("Score")
    ax.set_title("System One scaling (partial: 0.5B and 7B only)")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIG / "fig3_scaling.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    fig_reliability()
    fig_comparison()
    fig_scaling()
    print("Wrote figures to", FIG)
    for p in sorted(FIG.glob("*.png")):
        print(" -", p.name)
