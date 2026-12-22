"""Plot and summarise the surprise tails measured by surprise_tails.py.

An exponential tail is a straight line on the log scale. Uncertainty comes from
resampling whole texts, because tokens within a text depend on each other.

Usage: python experiments/plot_surprise.py [--data results/surprise]
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

RESULTS = Path(__file__).resolve().parents[1] / "results"
TITLES = {"news": "News articles", "reviews": "Movie reviews"}
HUMAN, EXPECTED, OWN, INK, SOFT = "#f47230", "#257de0", "#00b894", "#191919", "#666666"
WINDOWS = [(2, 6), (6, 10), (10, 14), (14, 18)]  # nats; where to estimate the decay rate
BOOT = 1000


def tail_counts(surprise, edges):
    """Per text: number of tokens with surprise >= t, for each t."""
    return (surprise[:, :, None] >= edges).sum(1)


def tail_expected(hist):
    """Per text: expected number of tokens with surprise >= t, for each bin edge t."""
    return hist[:, ::-1].cumsum(1)[:, ::-1]


def rates(tail, t):
    """Decay rate r in each window, for a tail that behaves like exp(-r t) there."""
    i = np.searchsorted(t, WINDOWS)
    with np.errstate(divide="ignore"):
        return np.log(tail[..., i[:, 0]] / tail[..., i[:, 1]]) / (i[:, 1] - i[:, 0]) / (t[1] - t[0])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default=RESULTS / "surprise")
    args = parser.parse_args()
    out = Path(args.data)
    rng = np.random.default_rng(0)

    fig, axes = plt.subplots(1, 2, figsize=(11, 5), sharey=True)
    for ax, source in zip(axes, TITLES):
        data = np.load(out / f"{source}.npz")
        n_texts, length = data[f"human_surprise"].shape
        t = np.arange(data[f"human_expected"].shape[1]) * float(data["bin"])
        counts = {
            "human": tail_counts(data[f"human_surprise"], t),
            "expected": tail_expected(data[f"human_expected"].astype(float)),
            "own": tail_counts(data[f"model_surprise"], t),
            "own_expected": tail_expected(data[f"model_expected"].astype(float)),
        }
        pick = rng.integers(n_texts, size=(BOOT, n_texts))
        tail, band, boots = {}, {}, {}
        for kind, c in counts.items():
            tail[kind] = c.sum(0) / (n_texts * length)
            boot = np.stack([c[i].sum(0) for i in pick]) / (n_texts * length)
            band[kind] = np.percentile(boot, [2.5, 97.5], axis=0)
            boots[kind] = boot

        print(f"\n{source}: {n_texts} texts, {n_texts * length} tokens per curve")
        print("  decay rate by range of t (1 = the rate in the proof), with 95% intervals")
        for kind in counts:
            lo, hi = np.percentile(rates(boots[kind], t), [2.5, 97.5], axis=0)
            print(f"  {kind:13s}" + "".join(f"  {w[0]}-{w[1]}: {x:.2f} ({a:.2f}-{b:.2f})"
                                           for w, x, a, b in zip(WINDOWS, rates(tail[kind], t), lo, hi)))
        print("     t     human  expected  human/expected (95% interval)       own  own expected")
        for x in (2, 5, 8, 10, 12, 14, 16, 18, 20):
            i = np.searchsorted(t, x)
            ratio = tail["human"][i] / tail["expected"][i]
            lo, hi = np.percentile(boots["human"][:, i] / boots["expected"][:, i], [2.5, 97.5])
            print(f"  {x:4d}  {tail['human'][i]:.2e}  {tail['expected'][i]:.2e}  {ratio:9.2f} ({lo:.2f} to {hi:.2f})  "
                  f"{tail['own'][i]:.2e}  {tail['own_expected'][i]:.2e}   (human tokens {counts['human'][:, i].sum()})")
        print("  sampling check, own / own expected (should include 1): " + "  ".join(
            "t={}: {:.2f} ({:.2f}-{:.2f})".format(x, tail["own"][i] / tail["own_expected"][i],
                *np.percentile(boots["own"][:, i] / boots["own_expected"][:, i], [2.5, 97.5]))
            for x in (8, 12, 14, 16) for i in [np.searchsorted(t, x)]))
        for kind in ("human", "model"):
            s = data[f"{kind}_surprise"]
            print(f"  {kind}: mean surprise {s.mean():.3f}, expected {data[f'{kind}_entropy'].mean():.3f}, max {s.max():.1f}")

        ax.plot(t, np.minimum(1, int(data["vocab"]) * np.exp(-t)), color=SOFT, lw=1.5, ls="--",
                label="Proved limit for the model's own text, V·exp(−t)")
        ax.plot(t, tail["expected"], color=EXPECTED, lw=2, label="What the model expects")
        shown = t % 1 == 0
        ax.plot(t[shown], np.where(tail["own"] > 0, tail["own"], np.nan)[shown], "o", ms=6, color=OWN,
                label="Model's own text")
        keep = counts["human"].sum(0) >= 10
        ax.fill_between(t[keep], *band["human"][:, keep], color=HUMAN, alpha=0.25, lw=0)
        ax.plot(t[keep], tail["human"][keep], color=HUMAN, lw=2.5, label="Human text")
        ax.set(yscale="log", xlim=(0, 24), ylim=(1e-5, 1.3), xlabel="Surprise t, in nats")
        ax.set_title(TITLES[source], loc="left", fontsize=12, color=INK)
        ax.minorticks_off()
        ax.grid(color="#e7e7e7", lw=0.8)
        ax.set_axisbelow(True)
        ax.spines[:].set_visible(False)
        ax.tick_params(colors=SOFT, length=0)
        ax.xaxis.label.set_color(SOFT)
    axes[0].set_ylabel("Share of tokens with surprise ≥ t", color=SOFT)
    handles, labels = axes[0].get_legend_handles_labels()
    order = [3, 2, 1, 0]
    fig.legend([handles[i] for i in order], [labels[i] for i in order], loc="lower center", ncol=4,
               frameon=False, labelcolor=SOFT)
    fig.suptitle("How often is the model surprised by the next token?", x=0.01, ha="left", fontsize=14, color=INK)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(out / "tails.png", dpi=160)


if __name__ == "__main__":
    main()
