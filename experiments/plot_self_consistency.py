"""Analyse the repeated answers saved by self_consistency.py.

Usage: python experiments/plot_self_consistency.py
"""
import csv
import json
from collections import Counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from hallucination_tails import RESULTS
from plot_hallucination import INK, SOFT, WRONG, auc, show

FOLDER = RESULTS / "self_consistency"
SIZES = (2, 4, 6, 10, 20)
DELTA = 0.05


def disagreement(replies):
    """Estimated self-consistency error: 1 - share of the most common answer."""
    return 1 - Counter(replies).most_common(1)[0][1] / len(replies)


def margin(m, n):
    """Error margin with probability 1 - DELTA, for the average over m questions, n answers each.

    Hoeffding over questions + bias of at most 1/sqrt(n) + McDiarmid over the m*n answers.
    """
    log_term = np.log(4 / DELTA)
    return np.sqrt(log_term / (2 * m)), 1 / np.sqrt(n), np.sqrt(log_term / (2 * m * n))


def main():
    rows = list(csv.DictReader(open(FOLDER / "questions.csv")))
    rng = np.random.default_rng(0)
    replies = [json.loads(r["answers"]) for r in rows]
    wrong = np.array([r["correct"] == "0" for r in rows])
    n = len(rows)
    error = {k: np.array([disagreement(r[:k]) for r in replies]) for k in SIZES}
    full = error[SIZES[-1]]
    print(f"{n} questions, {SIZES[-1]} answers each; majority answer wrong for {wrong.mean():.1%}")

    print("\nEstimated average self-consistency error, by number of answers per question")
    for k in SIZES:
        show(f"n = {k}", lambda i, k=k: error[k][i].mean(), n, rng)
    parts = margin(n, SIZES[-1])
    print("  margin at 95%: {:.3f} = questions {:.3f} + bias {:.3f} + answers {:.3f}".format(sum(parts), *parts))

    print("\nTelling wrong majority answers from right ones (0.5 = useless, 1 = perfect)")
    for k in SIZES:
        show(f"disagreement among {k} answers", lambda i, k=k: auc(error[k][i], wrong[i]), n, rng)
    for key in ("mean_entropy", "first_token_entropy"):
        x = np.array([float(r[key]) for r in rows])
        show(key.replace("_", " "), lambda i, x=x: auc(x[i], wrong[i]), n, rng)

    print("\nConsistent but wrong")
    for limit in (0.1, 0.2, 0.3):
        group = full <= limit + 1e-9
        show(f"disagreement <= {limit:.0%}: {group.sum()} questions, share wrong",
             lambda i, g=group: wrong[i][g[i]].mean(), n, rng, "{:.1%}")
    order = [i for i in np.argsort(full, kind="stable") if wrong[i]][:12]
    for i in order:
        print(f"  {1 - full[i]:.0%}  {rows[i]['question'][:80]} | {rows[i]['majority'][:30]} | accepted: {rows[i]['accepted'][:30]}")

    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.7))
    edges = np.array([0, 0.2, 0.4, 0.6, 0.8, 0.9, 1.0])
    group = np.digitize(full - 1e-9, edges[1:-1])
    share = [wrong[group == g].mean() if (group == g).any() else np.nan for g in range(len(edges) - 1)]
    left.bar(range(len(share)), 100 * np.array(share), width=0.8, color=WRONG)
    for x, value in enumerate(share):
        if np.isfinite(value):
            left.text(x, 100 * value + 1.5, f"{value:.0%}", ha="center", color=INK, fontsize=10)
    left.set_xticks(range(len(share)), [f"{'≤' if g == 0 else '>'}{edges[1 if g == 0 else g]:.0%}\nn={(group == g).sum()}"
                                        for g in range(len(edges) - 1)])
    left.set(ylim=(0, 108), xlabel="Share of answers that disagree with the most common one")
    left.set_title("Percentage of questions answered wrong", loc="left", fontsize=12, color=INK)

    means = [100 * error[k].mean() for k in SIZES]
    right.plot(SIZES, means, color=WRONG, lw=2.5, marker="o", ms=7)
    for k, value in zip(SIZES, means):
        right.text(k, value + 3, f"{value:.0f}%", ha="center", color=INK, fontsize=10)
    right.set(ylim=(0, 100), xlim=(0, 21.5), xlabel="Answers per question (n)")
    right.set_xticks(SIZES)
    right.set_title("Estimated self-consistency error", loc="left", fontsize=12, color=INK)
    for ax in (left, right):
        ax.grid(axis="y", color="#e7e7e7", lw=0.8)
        ax.set_axisbelow(True)
        ax.spines[:].set_visible(False)
        ax.tick_params(colors=SOFT, length=0)
        ax.xaxis.label.set_color(SOFT)
    fig.tight_layout()
    fig.savefig(FOLDER / "disagreement.png", dpi=160)


if __name__ == "__main__":
    main()
