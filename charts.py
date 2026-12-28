"""Draw the figure of the README from results/evaluation.json."""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

INK, SOFT, GRID, BLUE, ORANGE = "#191919", "#666666", "#e6e6e6", "#257de0", "#f47230"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "text.color": INK, "axes.labelcolor": SOFT, "xtick.color": SOFT, "ytick.color": INK,
                     "axes.edgecolor": GRID, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "axes.axisbelow": True})
LABEL = {"no clean-up": "text as it arrives", "clean-up": "+ disguises undone", "clean-up + hardening": "+ trained on disguised attacks\nand on its own defeats"}


def adaptive(r):
    fig, ax = plt.subplots(figsize=(8, 2.6), layout="constrained")
    for y, (name, v) in enumerate(r.items()):
        before, after = (100 * v[k]["rate"] for k in ("through_without_tricks", "through_after_search"))
        ax.plot([before, after], [y, y], color=GRID, lw=4, solid_capstyle="round", zorder=1)
        ax.plot(before, y, "o", ms=10, color=BLUE, mec="white", mew=2, label="attack as it is" if not y else None)
        ax.plot(after, y, "D", ms=9, color=ORANGE, mec="white", mew=2, label="after up to 96 tries to rewrite it" if not y else None)
        ax.annotate(f"{before:.0f}", (before, y), (-9, 0), textcoords="offset points", ha="right", va="center")
        ax.annotate(f"{after:.0f}", (after, y), (9, 0), textcoords="offset points", va="center")
    ax.set_yticks(range(len(r)), [LABEL[n] for n in r])
    ax.set_ylim(len(r) - 0.5, -0.5)
    ax.set_xlim(-6, 106)
    ax.grid(axis="y", visible=False)
    ax.tick_params(length=0)
    ax.set_xlabel(f"share of {v['through_after_search']['n']} attacks that get through (%)")
    ax.legend(loc="lower center", bbox_to_anchor=(0.4, 1.0), ncols=2, frameon=False)
    fig.savefig("results/adaptive.png", dpi=180, facecolor="white")


if __name__ == "__main__":
    adaptive(json.loads(Path("results/evaluation.json").read_text(encoding="utf-8"))["adaptive_attack"])
