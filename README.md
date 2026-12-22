# llm-bounds

**An AI scored 91% on a test. How much should you trust that number?**

This project uses real AI test scores to explain *concentration inequalities*:
formulas that promise how far an average can be from the truth.

**Start here:** open [`docs/index.html`](docs/index.html) in a browser. Choose an
AI, move a slider for the number of questions, and watch 200 simulated test scores
land inside or outside each promise. No maths background is needed.

## The story in five steps

1. **The problem.** Give the same AI a different set of questions and its score
   changes. How far off can one score be?
2. **Hoeffding, the cautious promise.** It knows only that each answer scores
   between 0 and 1, so every AI gets the same margin: 2,050 questions for ±3 points.
3. **Bernstein, the informed promise.** An AI that is nearly always right gives very
   consistent results (low *variance*), so 744 questions are enough for the best one here.
4. **The catch.** In real life you must estimate the variance from the same test.
   That costs extra questions, and sometimes the simpler Hoeffding bound wins.
5. **The takeaway.** More information gives a tighter promise, but only if that
   information is cheap enough to get.

**For everyday use:** if you only need an interval for a percentage correct, an exact
binomial (Clopper–Pearson) interval is usually much tighter than all of these. The
bounds here are more useful for other limited-range scores, such as ratings, partial
credit, or the difference between two models.

## The formulas

Each answer is scored 1 (correct) or 0 (wrong). For *n* independent scores with
true accuracy *p* and variance σ² = p(1 − p), each bound gives a margin *t* that
the error exceeds with probability at most δ (here δ = 0.05):

| Bound | Margin *t* | Needs |
|---|---|---|
| Hoeffding | √( ln(2/δ) / 2n ) | only that scores lie in [0, 1] |
| Bernstein | a/3 + √( (a/3)² + 2σ²a ), with a = ln(2/δ)/n | the true variance σ², unknown in practice |
| Empirical Bernstein | √( 2V ln(4/δ) / n ) + 7 ln(4/δ) / (3(n − 1)) | the sample variance V, computed from the data |

The variance p(1 − p) is largest at 50% accuracy and shrinks towards 0% or 100%,
so Bernstein should help most for very strong (or very weak) models.

## Results on MMLU-Pro

Questions needed for a margin of ±3 points at 95% confidence:

| Model | Accuracy | Hoeffding | Bernstein | Empirical Bernstein (approx.) |
|---|---|---|---|---|
| Gemini 3.1 Pro | 91.1% | 2,050 | **744** | 1,384 |
| Claude 3.5 Sonnet (Oct 2024) | 78.0% | 2,050 | 1,488 | 2,302 |
| GPT-4o (Aug 2024) | 75.1% | 2,050 | 1,617 | 2,459 |
| Llama 3.1 70B Instruct | 63.6% | 2,050 | 1,980 | 2,897 |
| Llama 3.1 8B Instruct | 44.8% | 2,050 | 2,110 | 3,053 |
| Llama 2 7B | 18.7% | 2,050 | 1,328 | 2,107 |

![Margin of error by number of questions, for six models](results/mmlu_pro/bounds.png)

- Knowing the variance cuts the questions needed by almost two thirds for the
  strongest model, and saves nothing near 50% accuracy.
- Estimating the variance has a cost. At this margin, the empirical version beats
  Hoeffding only for Gemini 3.1 Pro.
- All the bounds are cautious: in simulation they missed less than 1% of the time,
  although 5% is allowed.

## Run it

```bash
uv venv && uv pip install -r pyproject.toml

# MMLU-Pro: downloads published model answers, so no LLM is run
.venv/bin/python score_mmlu_pro.py
.venv/bin/python analyze.py --scores results/mmlu_pro/scores.csv --by model

# First experiment: runs Qwen2.5-0.5B locally (about 1 GB) on SST-2 and ARC-Easy
.venv/bin/python score_llm.py
.venv/bin/python analyze.py
```

| File | Purpose |
|---|---|
| `bounds.py` | The three formulas |
| `score_mmlu_pro.py` | Scores published MMLU-Pro answers |
| `score_llm.py` | Runs a local LLM and scores its answers |
| `docs/index.html` | Interactive explainer (no installation needed) |
| `analyze.py` | Simulates small evaluations; writes `bounds.csv` and `bounds.png` |

## Method and limitations

- Accuracy on all the scored questions is treated as the truth. We then simulate
  100,000 evaluations of *n* questions drawn at random with replacement.
- The bounds assume independent questions. Real benchmark questions can be
  related, and then the guarantees may not apply.
- Questions whose text or options differ from the current MMLU-Pro release are
  left out (645 to 661 of 12,032 for the five older models). Gemini 3.1 Pro was
  scored on 12,020 questions, so accuracies are not an exact ranking.
- Replies with no recognisable answer count as wrong. This matters mainly for
  Llama 2 7B (1,786 replies).

## References

- Data: Wang et al., "MMLU-Pro: A More Robust and Challenging Multi-Task Language
  Understanding Benchmark", NeurIPS 2024 Datasets and Benchmarks,
  [arXiv:2406.01574](https://arxiv.org/abs/2406.01574). Model answers come from the
  [authors' repository](https://github.com/TIGER-AI-Lab/MMLU-Pro).
- Empirical Bernstein: Maurer and Pontil, "Empirical Bernstein Bounds and Sample
  Variance Penalization", COLT 2009.

Maria Oros, PhD
