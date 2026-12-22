"""Which bound is tighter? Draws results/which_bound.png.

On [0, 1], with t = Hoeffding's margin, Bernstein (known variance) is tighter
exactly when  variance + t/3 < 1/4.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from bounds import hoeffding

OUT = Path(__file__).resolve().parents[1] / "results/which_bound.png"
DELTA = 0.05
EXAMPLES = [("Gemini 3.1 Pro\n91% correct", 0.081, "right"), ("Llama 3.1 8B\n45% correct", 0.247, "left")]


def main():
    n = np.geomspace(25, 5000, 400)
    boundary = 0.25 - hoeffding(n, DELTA) / 3

    fig, ax = plt.subplots(figsize=(9, 4.6))
    ax.fill_betweenx(n, 0, boundary, color="#f47230", alpha=0.18, lw=0)
    ax.fill_betweenx(n, boundary, 0.25, color="#257de0", alpha=0.22, lw=0)
    ax.plot(boundary, n, color="#191919", lw=2)
    ax.text(0.02, 1500, "Bernstein is tighter", fontsize=14, weight="bold", color="#191919")
    ax.text(0.246, 29, "Hoeffding is tighter", fontsize=12, weight="bold", color="#191919", ha="right")
    for name, var, side in EXAMPLES:
        ax.plot(var, 100, "o", ms=9, color="#191919", clip_on=False, zorder=3)
        left = side == "left"
        ax.annotate(name, (var, 100), xytext=(-10 if left else 10, 0), textcoords="offset points",
                    ha="right" if left else "left", va="center", fontsize=10, color="#191919")
    ax.set(yscale="log", xlim=(0, 0.25), ylim=(25, 5000),
           xlabel="Variance of one score (0.25 is the maximum on [0, 1])", ylabel="Number of scores (n)")
    ax.set_yticks([25, 100, 500, 2000, 5000], ["25", "100", "500", "2,000", "5,000"])
    ax.minorticks_off()
    ax.tick_params(colors="#666666", length=0, pad=8)
    ax.xaxis.label.set_color("#666666")
    ax.yaxis.label.set_color("#666666")
    ax.spines[:].set_visible(False)
    fig.tight_layout()
    fig.savefig(OUT, dpi=160)


if __name__ == "__main__":
    main()
