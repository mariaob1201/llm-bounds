# Hallucination through tail bounds

*Who wrote the James Bond novel Solo?* A small LLM answers **"Ian Fleming"** and gives that
answer a 64% probability. The author is William Boyd.

> **Research question:** Can the tail of an LLM's surprise reveal a hallucination, and
> which concentration inequality is justified for studying it?

**Surprise** is −log p(token): the less likely the model thought a token was, the larger it is.

## Findings

1. **Freedman's inequality fits; Hoeffding's does not.** Surprise has an exponential tail
   and no useful upper limit, and tokens depend on each other.
2. **Tail bounds cannot detect hallucinations by themselves.** They hold for true and false
   answers alike.
3. **The signal is in what the model expected.** Wrong answers appear mostly where it was
   already uncertain, and confident mistakes stay hidden.

## Theory

**The tail is exponential.** Suppose the model samples its own text from a vocabulary of V
tokens. At every step, the tokens with surprise of at least *t* are those with
p ≤ e^(−t), and there are at most V of them:

> P(surprise ≥ t) ≤ V · e^(−t)

**The excess is a martingale.** At each step, the surprise the model expects is its entropy
H. Over a whole answer, let

> excess = Σ (surprise − H)

Each term has mean zero given the previous tokens. That is what Freedman's inequality needs:

| Inequality | Assumes | LLM surprise |
|---|---|---|
| Hoeffding | independent, fixed range | neither holds |
| Bernstein | independent, exponential tail | only the tail holds |
| **Freedman** | martingale, exponential tail | **both hold** |

**Hallucinating does not change the type of tail.** If a share π of answers is wrong, then

> P(excess ≥ t | wrong) ≤ P(excess ≥ t) / π

so wrong answers can only have a larger constant.

## Experiments

**1. Is the tail exponential in practice?** We measure the surprise of Qwen2.5-0.5B on 1,000
news articles and movie reviews. The proof covers only the model's own text, yet human text
also stays under the limit and shows no sign of a heavy tail.

![Share of tokens with surprise above t, for human text and the model's own text](results/surprise/tails.png)

**2. Do wrong answers look different?** The same model answers 4,000 trivia questions from
memory. It gets 86.5% of them wrong.

![Wrong answers are more surprising, but some unsurprised answers are also wrong](results/hallucination/tails.png)

How well does each part of the surprise separate wrong answers from right ones?

| Part | Score (0.5 = useless, 1 = perfect) | 95% interval |
|---|---|---|
| Excess: what the inequalities control | 0.58 | 0.56 to 0.60 |
| **Expected: the entropy** | **0.87** | 0.86 to 0.89 |

The average excess over all answers is 0.01 (−0.13 to 0.15), as the martingale predicts. And
of the 192 least surprising answers, 18% are still wrong, including the one about *Solo*.

## Limitations

- This is one small model that is usually wrong. Larger models may behave differently.
- "Wrong" means that no accepted answer appears in the reply. It stands in for hallucination,
  and a few labels will be mistaken.
- The theory needs sampling at temperature 1. Chat assistants often use other settings.
- Entropy is already known to help detect hallucinations (Farquhar et al., 2024). The aim here
  is to explain it with tail bounds, not to propose a new detector.

## Learn more

- **[Warm-up: Hoeffding or Bernstein?](docs/warm-up.md)** When to use each one, with two
  simple models: uniform and rare event.

<details>
<summary><b>Run the code</b></summary>

```bash
uv venv && uv pip install -r pyproject.toml
.venv/bin/python experiments/surprise_tails.py        # experiment 1, about 10 minutes on an Apple M4 Max
.venv/bin/python experiments/plot_surprise.py
.venv/bin/python experiments/hallucination_tails.py   # experiment 2, about 2 minutes
.venv/bin/python experiments/plot_hallucination.py
```

| Folder | Contents |
|---|---|
| `experiments/` | the hallucination experiments and their plots |
| `warm_up/` | the Hoeffding and Bernstein bounds, and tests on real benchmarks |
| `results/` | data and figures written by both |
| `docs/` | the warm-up text and its interactive page |

</details>

## References

- D. A. Freedman, "On Tail Probabilities for Martingales", Annals of Probability, 1975.
- S. Farquhar et al., "Detecting hallucinations in large language models using semantic
  entropy", Nature, 2024.
- M. Joshi et al., "TriviaQA", ACL 2017, [arXiv:1705.03551](https://arxiv.org/abs/1705.03551).
- Texts: CNN/DailyMail and IMDB. Model: Qwen2.5-0.5B.

Maria Oros, PhD
