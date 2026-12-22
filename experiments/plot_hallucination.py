"""Compare the surprise of right and wrong answers saved by hallucination_tails.py.

Usage: python experiments/plot_hallucination.py
"""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

RIGHT, WRONG, INK, SOFT = "#257de0", "#f47230", "#191919", "#666666"
FOLDER = Path(__file__).resolve().parents[1] / "results/hallucination"
BOOT = 1000


def auc(score, wrong):
    """Chance that a random wrong answer scores higher than a random right one (ties count half)."""
    values, inverse, counts = np.unique(score, return_inverse=True, return_counts=True)
    ranks = (np.cumsum(counts) - (counts - 1) / 2)[inverse]
    n1, n0 = wrong.sum(), (~wrong).sum()
    return (ranks[wrong].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def interval(function, n, rng):
    values = [function(rng.integers(n, size=n)) for _ in range(BOOT)]
    return np.nanpercentile(values, [2.5, 97.5])


def show(label, function, n, rng, fmt="{:.3f}"):
    lo, hi = interval(function, n, rng)
    print(f"  {label:58s} " + fmt.format(function(np.arange(n))) + f"  ({fmt.format(lo)} to {fmt.format(hi)})")


def main():
    rows = list(csv.DictReader(open(FOLDER / "answers.csv")))
    rng = np.random.default_rng(0)
    col = {k: np.array([float(r[k]) for r in rows]) for k in
           ("correct", "tokens", "finished", "surprise", "entropy", "variance", "max_token_surprise", "first_token_entropy")}
    wrong, n = col["correct"] == 0, len(rows)
    s = col["surprise"]
    excess = s - col["entropy"]
    print(f"{n} answers, {wrong.mean():.1%} wrong, {col['finished'].mean():.1%} finished, 95% intervals in brackets")

    print("\nMartingale check: surprise minus expected surprise, per answer")
    show("all answers (theory: 0)", lambda i: excess[i].mean(), n, rng)
    show("all answers, squared / variance (theory: 1)", lambda i: (excess[i] ** 2).mean() / col["variance"][i].mean(), n, rng)
    show("wrong answers", lambda i: excess[i][wrong[i]].mean(), n, rng)
    show("right answers", lambda i: excess[i][~wrong[i]].mean(), n, rng)

    print("\nUpper tail: P(surprise >= t)      right     wrong")
    for t in (2, 5, 10, 20, 30, 40, 60, 80):
        print(f"  t = {t:3d}                      {(s[~wrong] >= t).mean():8.4f}  {(s[wrong] >= t).mean():8.4f}"
              f"   ({(s[~wrong] >= t).sum()} and {(s[wrong] >= t).sum()} answers)")

    print("\nTelling wrong from right (0.5 = useless, 1 = perfect)")
    for label, x in (("total surprise", s), ("surprise per token", s / col["tokens"]),
                     ("most surprising token", col["max_token_surprise"]),
                     ("surprise minus expected", excess),
                     ("expected surprise (entropy), total", col["entropy"]),
                     ("entropy of the first token", col["first_token_entropy"])):
        show(label, lambda i, x=x: auc(x[i], wrong[i]), n, rng)

    print("\nLower tail: how often are unsurprised answers wrong?")
    for t in (0.5, 1, 2, 3, 5):
        show(f"surprise <= {t} (probability >= {np.exp(-t):.0%}), {int((s <= t).sum())} answers",
             lambda i, t=t: wrong[i][s[i] <= t].mean(), n, rng, "{:.1%}")

    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.9))
    t = np.linspace(0, 80, 321)
    for mask, color, label in ((wrong, WRONG, "Wrong answers"), (~wrong, RIGHT, "Right answers")):
        counts = (s[mask][:, None] >= t).sum(0)
        keep = counts >= 5
        left.plot(t[keep], counts[keep] / mask.sum(), color=color, lw=2.5, label=label)
    left.set(yscale="log", xlim=(0, 80), xlabel="Surprise of the whole answer t, in nats")
    left.set_title("Share of answers with surprise ≥ t", loc="left", fontsize=12, color=INK)
    left.legend(frameon=False, labelcolor=SOFT)

    edges = np.array([0, 1, 2, 3, 5, 8, 12, 20, np.inf])
    group = np.digitize(s, edges) - 1
    share = np.array([wrong[group == g].mean() for g in range(len(edges) - 1)])
    sizes = np.array([(group == g).sum() for g in range(len(edges) - 1)])
    right.bar(range(len(share)), 100 * share, width=0.8, color=WRONG)
    for x, (value, size) in enumerate(zip(share, sizes)):
        right.text(x, 100 * value + 1.5, f"{value:.0%}", ha="center", color=INK, fontsize=10)
    names = [f"{a:.0f}–{b:.0f}" for a, b in zip(edges[:-2], edges[1:-1])] + ["20+"]
    right.set_xticks(range(len(share)), [f"{a}\nn={b}" for a, b in zip(names, sizes)])
    right.set(ylim=(0, 108), xlabel="Surprise of the whole answer, in nats")
    right.set_title("Percentage of answers that are wrong", loc="left", fontsize=12, color=INK)
    for ax in (left, right):
        ax.minorticks_off()
        ax.grid(axis="y" if ax is right else "both", color="#e7e7e7", lw=0.8)
        ax.set_axisbelow(True)
        ax.spines[:].set_visible(False)
        ax.tick_params(colors=SOFT, length=0)
        ax.xaxis.label.set_color(SOFT)
    fig.tight_layout()
    fig.savefig(FOLDER / "tails.png", dpi=160)


if __name__ == "__main__":
    main()
