"""Step 2: compare the bounds with the real estimation error.

We treat each full question set as the population, so its accuracy p is the known
truth. We then imagine evaluating on only n questions, drawn at random WITH
replacement (which makes them i.i.d., as the theorems require), many times over.

Usage: python warm_up/analyze.py                                                  (SST-2, ARC-Easy)
       python warm_up/analyze.py --scores results/mmlu_pro/scores.csv --by model   (MMLU-Pro)
"""
import argparse
import csv
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from bounds import bernstein, empirical_bernstein, hoeffding

RESULTS = Path(__file__).resolve().parents[1] / "results"
SIZES = [25, 50, 100, 200, 500, 1000, 2000, 5000]
TRIALS = 100_000
TITLES = {"sst2": "Movie sentiment (SST-2)", "arc_easy": "Science questions (ARC-Easy)"}
STYLE = {  # column -> (label, color)
    "hoeffding": ("Hoeffding", "#257de0"),
    "bernstein": ("Bernstein (true variance)", "#f47230"),
    "emp_bernstein": ("Empirical Bernstein (average)", "#00b894"),
    "actual": ("Actual error", "#191919"),
}


def load_accuracy(path, by):
    scores = defaultdict(list)
    with open(path) as f:
        for row in csv.DictReader(f):
            scores[row[by]].append(int(row["correct"]))
    return {task: float(np.mean(s)) for task, s in scores.items()}


def questions_needed(margin, delta, var):
    """Smallest n whose margin is at most `margin` (empirical: plugging in the true variance)."""
    n = np.arange(2, 100_000)
    widths = (hoeffding(n, delta), bernstein(n, delta, var), empirical_bernstein(n, delta, var))
    return [int(n[np.argmax(w <= margin)]) for w in widths]


def simulate(p, n, delta, rng):
    # The number correct in n i.i.d. draws from a 0/1 population is Binomial(n, p).
    mean = rng.binomial(n, p, TRIALS) / n
    error = np.abs(mean - p)
    sample_var = mean * (1 - mean) * n / (n - 1)
    h = hoeffding(n, delta)
    b = bernstein(n, delta, p * (1 - p))
    eb = empirical_bernstein(n, delta, sample_var)
    return {
        "n": n,
        "actual": np.quantile(error, 1 - delta),
        "hoeffding": h,
        "bernstein": b,
        "emp_bernstein": eb.mean(),
        "miss_hoeffding": np.mean(error > h),
        "miss_bernstein": np.mean(error > b),
        "miss_emp_bernstein": np.mean(error > eb),
    }


def plot(results, accuracy, delta, path):
    cols = min(3, len(results))
    n_rows = -(-len(results) // cols)
    fig, axes = plt.subplots(n_rows, cols, figsize=(max(11, 4.4 * cols), 0.8 + 4 * n_rows),
                             sharey=True, squeeze=False)
    for ax in axes.flat[len(results):]:
        ax.set_visible(False)
    for ax, (task, rows) in zip(axes.flat, results.items()):
        for key, (label, color) in STYLE.items():
            ax.plot([r["n"] for r in rows], [100 * r[key] for r in rows], color=color,
                    lw=2, marker="o", ms=5, ls="--" if key == "actual" else "-", label=label)
        ax.set(xscale="log", yscale="log", xlabel="Questions in the evaluation (n)")
        ax.set_xticks([25, 100, 500, 2000, 5000], ["25", "100", "500", "2,000", "5,000"])
        ax.set_yticks([1, 2, 5, 10, 20, 50], ["1", "2", "5", "10", "20", "50"])
        ax.minorticks_off()
        ax.grid(color="#e7e7e7", lw=0.8)
        ax.set_axisbelow(True)
        ax.spines[:].set_visible(False)
        ax.tick_params(colors="#666666", length=0)
        ax.xaxis.label.set_color("#666666")
        ax.set_title(f"{TITLES.get(task, task)}: {accuracy[task]:.1%} accuracy",
                     loc="left", fontsize=11, color="#191919")
    for ax in axes[:, 0]:
        ax.set_ylabel("Margin of error (± percentage points)", color="#666666")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False, labelcolor="#666666")
    fig.suptitle(f"How far can measured LLM accuracy be from the truth? ({1 - delta:.0%} confidence)",
                 x=0.01, ha="left", fontsize=13, color="#191919")
    fig.tight_layout(rect=(0, 0.33 / fig.get_figheight(), 1, 1))
    fig.savefig(path, dpi=160)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scores", default=RESULTS / "scores.csv")
    parser.add_argument("--by", choices=["task", "model"], default="task")
    parser.add_argument("--delta", type=float, default=0.05)
    args = parser.parse_args()

    rng = np.random.default_rng(0)
    accuracy = load_accuracy(args.scores, args.by)
    out = Path(args.scores).parent
    results = {t: [simulate(p, n, args.delta, rng) for n in SIZES] for t, p in accuracy.items()}

    with open(out / "bounds.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, [args.by, *next(iter(results.values()))[0]])
        writer.writeheader()
        for task, rows in results.items():
            writer.writerows({args.by: task, **r} for r in rows)

    for task, rows in results.items():
        p = accuracy[task]
        print(f"\n{task}: accuracy {p:.3f}, variance {p * (1 - p):.3f} (max possible 0.25)")
        print("margins in percentage points; miss = how often the true accuracy fell outside")
        print(f"{'n':>5} {'actual':>7} {'Hoeff':>7} {'Bern':>7} {'EmpBern':>8}   miss: Hoeff / Bern / EmpBern")
        for r in rows:
            print(f"{r['n']:>5} {100 * r['actual']:7.2f} {100 * r['hoeffding']:7.2f} "
                  f"{100 * r['bernstein']:7.2f} {100 * r['emp_bernstein']:8.2f}   "
                  f"{r['miss_hoeffding']:.3%} / {r['miss_bernstein']:.3%} / {r['miss_emp_bernstein']:.3%}")

    print("\nquestions needed for a margin of 3 points: Hoeffding / Bernstein / empirical Bernstein")
    for task, p in accuracy.items():
        print(f"{task}: " + " / ".join(map(str, questions_needed(0.03, args.delta, p * (1 - p)))))
    plot(results, accuracy, args.delta, out / "bounds.png")


if __name__ == "__main__":
    main()
