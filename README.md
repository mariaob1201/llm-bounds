# Hoeffding or Bernstein?

*I found it difficult to identify the right setting for Hoeffding and for Bernstein,
so I made the simplest real example I could.*

Both inequalities say how far the average of *n* independent values can be from the
true mean. The difference is **what you need to know first**.

## The setting

| What you know about each value | Use |
|---|---|
| Only its range | **Hoeffding** |
| Its range, and that its variance σ² is small (an upper limit is enough) | **Bernstein** |
| Its range, and you have plenty of data to estimate the variance | **Empirical Bernstein** |

## The rule

For values in [0, 1], let *t* be Hoeffding's margin. Bernstein is tighter exactly when

> **σ² + t/3 < 1/4**

Hoeffding always assumes the worst variance, 1/4. Bernstein uses the real one, but
pays a penalty of t/3.

![Bernstein is tighter when the variance is low or n is large](results/which_bound.png)

## One example

Two AI models answer the same number of test questions, 100, each marked right (1) or
wrong (0). How far can the measured accuracy be from the true one, at 95% confidence?

| Model | Variance | Hoeffding | Bernstein | Why |
|---|---|---|---|---|
| Gemini 3.1 Pro (91% correct) | 0.081 | ±13.6 points | **±9.0** | Consistent, so knowing the variance helps |
| Llama 3.1 8B (45% correct) | 0.247 | **±13.6 points** | ±14.8 | Almost a coin flip, so the worst case is nearly true |

Try your own values: open [`docs/index.html`](docs/index.html) in a browser.

## Beyond a fixed range: the tails decide

| Tails | Examples | Tool |
|---|---|---|
| Bounded | right/wrong answers, ratings | Hoeffding or Bernstein |
| Sub-Gaussian: fall at least as fast as e^(−t²) | normal | Hoeffding type |
| Sub-exponential: fall at least as fast as e^(−t) | exponential, chi-square, Poisson | Bernstein type |
| Heavy | Pareto, log-normal | neither (for example, median of means) |

Each of the first three families contains the one above it.

<details>
<summary><b>Formulas, and where the rule comes from</b></summary>

With probability at least 1 − δ, the average is within *t* of the mean:

| Bound | Margin *t* |
|---|---|
| Hoeffding | √( ln(2/δ) / 2n ) |
| Bernstein | a/3 + √( (a/3)² + 2σ²a ), with a = ln(2/δ)/n |
| Empirical Bernstein | √( 2V ln(4/δ) / n ) + 7 ln(4/δ) / (3(n − 1)), with V the sample variance |

As probabilities, Hoeffding is 2 exp(−2nt²) and Bernstein is 2 exp(−nt² / (2σ² + 2t/3)).
Bernstein's is smaller when 2σ² + 2t/3 < 1/2, which is the rule above.

</details>

<details>
<summary><b>Run the code</b></summary>

```bash
uv venv && uv pip install -r pyproject.toml
.venv/bin/python which_bound.py       # the picture above
.venv/bin/python score_mmlu_pro.py    # downloads published model answers
.venv/bin/python analyze.py --scores results/mmlu_pro/scores.csv --by model
```

`bounds.py` has the formulas. The last command tests the bounds by simulation on six
models ([results](results/mmlu_pro/bounds.png)): they missed less than 1% of the time,
and 5% is allowed. `score_llm.py` runs a small model locally on two other datasets.

</details>

<details>
<summary><b>Limitations</b></summary>

- The values must be independent. Related test questions break this.
- For a plain percentage correct, an exact binomial (Clopper–Pearson) interval is usually
  much tighter. Accuracy is used here because it is the simplest example.
- The models' accuracies on about 12,000 MMLU-Pro questions are treated as the truth.
  Questions that have since changed are left out, and replies with no recognisable answer
  count as wrong.

</details>

## References

- Data: Wang et al., "MMLU-Pro: A More Robust and Challenging Multi-Task Language
  Understanding Benchmark", NeurIPS 2024 Datasets and Benchmarks,
  [arXiv:2406.01574](https://arxiv.org/abs/2406.01574). Model answers come from the
  [authors' repository](https://github.com/TIGER-AI-Lab/MMLU-Pro).
- Empirical Bernstein: Maurer and Pontil, "Empirical Bernstein Bounds and Sample
  Variance Penalization", COLT 2009.

Maria Oros, PhD
