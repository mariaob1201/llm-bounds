# Hallucination through tail bounds

> **Repeating an answer doesn't make it true. Tail bounds tell us how much the repetition is
> worth.**

*Who wrote the James Bond novel Solo?* A small LLM answers **"Ian Fleming"** and gives that
answer a 64% probability. The author is William Boyd.

> **Research question:** Can an LLM's own behaviour reveal a hallucination, and which
> concentration inequality is justified for studying it?

We look at two signals:

- **Surprise**, −log p(token): the less likely the model thought a token was, the larger it is.
- **Self-consistency**: whether the model repeats the same answer when asked again.

## Findings

1. **Each signal has its own inequality.** Surprise has an exponential tail and dependent
   tokens, so it needs Freedman's. Self-consistency is bounded and comes from independent
   answers, so Hoeffding's and Bernstein's apply.
2. **Tail bounds do not detect hallucinations by themselves.** They hold for true and false
   answers alike. They tell us how far to trust a measurement.
3. **The signal is the model's uncertainty.** Asking 20 times and counting disagreements
   separates wrong answers from right ones better than entropy does.
4. **Confident mistakes stay hidden** from both signals.

## Theory 1: surprise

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

The martingale and its exponential tail bound are not new: Radvand et al. (2025) prove them to
detect LLM-written text. Here we apply them to wrong answers.

## Theory 2: self-consistency

Following Nowak (2025), ask question *x* several times. Its self-consistency error is the
chance that an answer differs from the model's most likely one:

> E(x) = 1 − max p(answer | x)

Estimate it from *n* answers with the observed frequencies, and average over *m* questions.
Nowak bounds the mean squared error for yes/no questions, and lists a high-probability version
and more than two answers as possible extensions. This works out both together. With probability at least 1 − δ,
and L = ln(4/δ):

> error ≤ √(L / 2m) + 1/√n + √(L / 2mn)

- The first term is Hoeffding over questions. If the variance σ² of E(x) is known to be small,
  Bernstein replaces it with √(2σ²L/m) + 2L/(3m).
- The second is a **bias** that more questions cannot remove. The estimate converges to the
  truth only if *m* and *n* both grow.

<details>
<summary><b>Proof</b></summary>

Let Ê(x) be the estimate for one question, and split the error in three:

1. **Questions.** The average of E(x₁), …, E(xₘ) is a mean of independent values in [0, 1].
   Apply Hoeffding (or Bernstein) with probability δ/2.
2. **Bias.** The largest frequency differs from the largest probability by at most the
   Euclidean distance between the two vectors. Its expected value is at most
   √( Σ p(1 − p) / n ) ≤ 1/√n.
3. **Answers.** Given the questions, changing one of the *mn* answers changes the average by at
   most 1/(mn). McDiarmid's inequality gives √(L / 2mn) with probability δ/2.

Add the three parts. For yes/no questions, Nowak's sharper bias bound, 1/√(2πn), can replace
1/√n when *n* is even.

</details>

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

**3. Does the model contradict itself when it is wrong?** We ask 1,000 of the questions 20 times
each and check whether the most common answer is right.

![The more the answers disagree, the more often the most common one is wrong](results/self_consistency/disagreement.png)

| Signal, on the same questions | Score | 95% interval |
|---|---|---|
| Entropy, averaged over the 20 answers | 0.81 | 0.78 to 0.85 |
| Disagreement among 4 answers | 0.73 | 0.69 to 0.77 |
| **Disagreement among 20 answers** | **0.87** | 0.85 to 0.90 |

- **The bias is visible.** The estimated error grows from 46% with 2 answers per question to
  80% with 20, so a few repeats make a model look more consistent than it is.
- **The bound is safe but loose.** Here it gives ±28 points, of which 22 are the bias term.
- **Consistent is not the same as correct.** In 41 questions at least 80% of the answers agree,
  and 15% of those are still wrong. The capital of Belize is "Belize City" 18 times out of 20
  (it is Belmopan).

## Limitations

- This is one small model that is usually wrong. Larger models may behave differently.
- "Wrong" means that no accepted answer appears in the reply. It stands in for hallucination,
  and a few labels will be mistaken.
- The theory needs sampling at temperature 1. Chat assistants often use other settings.
- Two answers count as the same only if their text matches after removing case, punctuation and
  articles, so different wordings look like disagreement.
- Entropy and repeated answers are already known to help detect hallucinations (Farquhar et al.,
  2024). The aim here is to explain them with tail bounds, not to propose a new detector.
- We searched the literature in December 2026 and did not find the self-consistency bound stated
  elsewhere, but it is an exercise with standard tools, not a new method. For yes/no questions,
  better estimators than observed frequencies are known (Tian et al., 2017; Vinayak et al., 2019).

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
.venv/bin/python experiments/self_consistency.py      # experiment 3, about 10 minutes
.venv/bin/python experiments/plot_self_consistency.py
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
- R. Nowak, "Estimating the Self-Consistency of LLMs", 2025,
  [arXiv:2509.19489](https://arxiv.org/abs/2509.19489).
- T. Radvand et al., "Zero-Shot Statistical Tests for LLM-Generated Text Detection using Finite
  Sample Concentration Inequalities", 2025, [arXiv:2501.02406](https://arxiv.org/abs/2501.02406).
- K. Tian, W. Kong and G. Valiant, "Learning Populations of Parameters", NeurIPS 2017,
  [arXiv:1709.02707](https://arxiv.org/abs/1709.02707).
- R. K. Vinayak et al., "Maximum Likelihood Estimation for Learning Populations of Parameters",
  2019, [arXiv:1902.04553](https://arxiv.org/abs/1902.04553).
- S. Farquhar et al., "Detecting hallucinations in large language models using semantic
  entropy", Nature, 2024.
- M. Joshi et al., "TriviaQA", ACL 2017, [arXiv:1705.03551](https://arxiv.org/abs/1705.03551).
- Texts: CNN/DailyMail and IMDB. Model: Qwen2.5-0.5B.

Maria Oros, PhD
