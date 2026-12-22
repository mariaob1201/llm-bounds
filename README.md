# Hoeffding or Bernstein?

> **Research question:** How many answers must we check before we can trust an LLM's
> score, and when does knowing the variance of its scores reduce that number?

**Why it makes sense**

- **Checking answers is expensive.** Each one costs model time and often a human reviewer,
  so the number of answers is the real budget.
- **LLM scores vary by very different amounts.** A model that is nearly always right, or
  that rarely fails, has low variance. One that is right half the time has the maximum.
- **The two inequalities treat this differently.** Hoeffding uses only the range of the
  scores, so for a given margin it asks for the same number whatever the model. Bernstein
  also uses the variance.

**Short answer:** it helps when the variance is low, and most of all for rare failures.
Answers needed at 95% confidence:

| Goal | Hoeffding | Bernstein |
|---|---|---|
| Accuracy within ±3 points, model about 45% correct | 2,050 | 2,110 |
| Accuracy within ±3 points, model about 91% correct | 2,050 | **744** |
| Failure rate within ±0.5 points, model fails 1% of the time | 73,778 | **3,414** |

Bernstein's numbers assume the variance, or an upper limit on it, is known beforehand.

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

## The LLM setup

Testing an LLM means averaging scores: ask *n* questions, score each answer between 0
and 1, and report the mean. The inequalities say how far that mean can be from the
model's true score.

Here, two real models answer 100 questions each, marked right (1) or wrong (0). How far can the measured accuracy be from the true one, at 95% confidence?

| Model | Variance | Hoeffding | Bernstein | Why |
|---|---|---|---|---|
| Gemini 3.1 Pro (91% correct) | 0.081 | ±13.6 points | **±9.0** | Consistent, so knowing the variance helps |
| Llama 3.1 8B (45% correct) | 0.247 | **±13.6 points** | ±14.8 | Almost a coin flip, so the worst case is nearly true |

Try your own values: open [`docs/index.html`](docs/index.html) in a browser.

## Two simple models of LLM scores

The same setup, but simple enough to work out by hand. Suppose we score 10,000 answers
in one of two ways:

- **Quality rating:** a judge rates each answer from 0 to 1, and every rating is equally
  likely (a uniform distribution).
- **Rare failure:** each answer is harmful (1) with probability *q* = 0.01, otherwise
  fine (0).

At 95% confidence:

| Score | True mean | Variance | Hoeffding | Bernstein |
|---|---|---|---|---|
| **Quality rating** (uniform) | 0.5 | 1/12 | ±0.0136 | **±0.0080** |
| **Rare failure** (*q* = 0.01) | 0.01 | 0.0099 | ±0.0136 | **±0.0028** |

Hoeffding gives both the same margin, because it sees only the range. For the rare
failure that margin is larger than the failure rate itself, so it cannot tell a model that
fails 1% of the time from one that never fails. Bernstein can.

As *n* grows, the two cases differ in kind:

- **Quality rating:** the variance is fixed, so Bernstein improves only the **constant**
  (about 0.58 times Hoeffding's margin).
- **Rare failure with *q* → 0:** the variance shrinks too, so Bernstein improves the
  **rate**, and its margin divided by Hoeffding's goes to 0.

<details>
<summary><b>Derivation</b></summary>

Let the values lie in [0, M], and allow a failure probability of 2/n². Solving each
bound for *t*:

- Hoeffding: t = M √(log n / n)
- Bernstein: t ≤ 2σ √(log n / n) + (4/3) M log n / n

**Quality rating, uniform on [0, M].** σ = M/√12, so 2σ ≈ 0.58 M. The second Bernstein term vanishes
faster, so both margins are of order M √(log n / n), with different constants.

**Rare failure.** P(X = M) = qₙ and P(X = 0) = 1 − qₙ, so σ² = M² qₙ(1 − qₙ) ≤ M² qₙ and

> t_Bernstein / t_Hoeffding ≤ 2√qₙ + (4/3) √(log n / n) → 0 when qₙ → 0.

</details>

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
