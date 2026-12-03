"""Miss rate of every error category, cook and kitchen in each training run (docs/figures/runs_spread.{pdf,png}).

One panel per grouping, one row per run of the tuned Omnivore MLP on the official step split (test
phase, each run at its balanced threshold). Each dot is one group; hollow dots have fewer than 10
test error steps; the tick is the run's overall miss rate; person 2 and kitchen 2 are highlighted.
The numbers are the ones in docs/stability.md (scripts/stability_report.py).

    python scripts/runs_spread.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from steplens.calibrate import best_threshold  # noqa: E402

PRED = ROOT / "data" / "predictions"
OUT = ROOT / "docs" / "figures" / "runs_spread"
RUNS = ["omnivore_mlp_video_step_lr1e-4", "omnivore_mlp_video_step_lr1e-4-s1", "omnivore_mlp_video_step_lr1e-4-s2"]
SCORED = ["preparation", "measurement", "order", "timing", "technique", "temperature"]
MIN_N = 10
PANELS = [("category", "by error category", None), ("cook", "by cook  ·  person 2 in blue", "2"),
          ("kitchen", "by kitchen  ·  kitchen 2 in blue", "2")]
INK, MUTED, GRID, DOT, ACCENT, SURFACE = "#1f1f1f", "#5f5f5f", "#e3e3e3", "#8a8a8a", "#1f6fd0", "#ffffff"


def run_groups(model_id: str, steps: pd.DataFrame) -> dict:
    """Overall miss rate and (name, n, rate) of every category, cook and kitchen on the run's test error steps."""
    p = pd.read_parquet(PRED / model_id / "steps.parquet").set_index("step_key")
    d = steps.loc[p.index].copy()
    d["score"], d["phase"] = p["score"].values, p["phase"].values
    val = d[d["phase"] == "val"]
    t = best_threshold(val["has_errors"].values.astype(bool), val["score"].values, "balanced")
    d = d[(d["phase"] == "test") & d["has_errors"].astype(bool)]
    missed = d["score"] <= t

    def by(col):
        return [(str(v), int(m.sum()), float(missed[m].mean())) for v in sorted(d[col].unique()) for m in [d[col] == v]]

    return dict(overall=float(missed.mean()),
                category=[(k, int(m.sum()), float(missed[m].mean())) for k in SCORED for m in [d[f"err_{k}"].astype(bool)]],
                cook=by("person_id"), kitchen=by("environment_id"))


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    steps = pd.read_parquet(ROOT / "data" / "processed" / "steps.parquet").set_index("step_key")
    runs = [run_groups(m, steps) for m in RUNS]
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
                         "font.size": 7, "pdf.fonttype": 42, "axes.linewidth": 0.5})
    fig, axes = plt.subplots(len(PANELS), 1, figsize=(3.45, 2.85), sharex=True)     # one column of the paper
    for ax, (key, title, highlight) in zip(axes, PANELS):
        for i, r in enumerate(runs):
            y = len(runs) - 1 - i                                                    # run 1 on top
            ax.plot([0, 100], [y, y], color=GRID, lw=0.5, zorder=1)
            # hollow dots first, the highlighted group last, so it is never hidden
            for name, n, rate in sorted(r[key], key=lambda g: (g[0] == highlight, g[1] >= MIN_N)):
                x, hi = 100 * rate, name == highlight
                if n < MIN_N:
                    ax.scatter(x, y, s=17, facecolors=SURFACE, edgecolors=DOT, linewidths=0.7, zorder=3)
                else:
                    ax.scatter(x, y, s=34 if hi else 26, facecolors=ACCENT if hi else DOT, edgecolors=SURFACE,
                               linewidths=0.8, zorder=5 if hi else 4)
                if hi:
                    ax.annotate(f"{x:.0f}%", (x, y), xytext=(5, 0), textcoords="offset points", ha="left", va="center",
                                color=ACCENT, fontsize=6.5, fontweight="bold", zorder=8,
                                bbox=dict(boxstyle="square,pad=0.08", fc=SURFACE, ec="none"))
                print(f"{key:8s} run {i + 1} {name:12s} n={n:3d} missed {100 * rate:5.1f}%")
            ax.plot([100 * r["overall"]] * 2, [y - 0.27, y + 0.27], color=INK, lw=1.2, zorder=7, solid_capstyle="butt")
        ax.set_ylim(-0.55, len(runs) - 0.45)
        ax.set_yticks(range(len(runs) - 1, -1, -1), [f"run {i + 1}" for i in range(len(runs))], color=MUTED)
        ax.tick_params(axis="y", length=0, pad=2)
        ax.tick_params(axis="x", length=2, width=0.5, color=MUTED, labelcolor=MUTED)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color(MUTED)
        ax.text(0, 1.0, title, transform=ax.transAxes, ha="left", va="bottom", color=INK, fontsize=7.5, fontweight="bold")
    axes[-1].set_xlim(-2, 102)
    axes[-1].set_xticks(range(0, 101, 20), [f"{v}%" for v in range(0, 101, 20)])
    axes[-1].set_xlabel("share of the group's test error steps that the model misses", color=INK, labelpad=2)
    handles = [Line2D([], [], marker="o", ls="", ms=5, mfc=DOT, mec=SURFACE, label=f"group with $\\geq${MIN_N} test errors"),
               Line2D([], [], marker="o", ls="", ms=4, mfc=SURFACE, mec=DOT, mew=0.7, label="fewer"),
               Line2D([], [], marker="|", ls="", ms=7, mew=1.1, color=INK, label="run's overall rate")]
    fig.legend(handles=handles, loc="upper center", ncol=3, frameon=False, fontsize=6.5, handletextpad=0.3,
               columnspacing=1.2, bbox_to_anchor=(0.5, 1.005))
    fig.subplots_adjust(left=0.105, right=0.955, top=0.885, bottom=0.13, hspace=0.46)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT.with_suffix(".pdf"))
    fig.savefig(OUT.with_suffix(".png"), dpi=300)
    print(f"wrote {OUT.relative_to(ROOT)}.pdf and .png")


if __name__ == "__main__":
    main()
