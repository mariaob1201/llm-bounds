"""Do wrong answers have a different surprise tail from right ones?

The model answers trivia questions from memory (TriviaQA, no documents given),
sampling at temperature 1 with no top-k or top-p. For each answer we save, summed
over its tokens until the end of the line (or MAX_NEW tokens):
  surprise : -log p(token)
  entropy  : the surprise the model expected at each step
  variance : the variance of the surprise at each step
(surprise - entropy) is a martingale, the setting of Freedman's inequality.

"Wrong" means that no accepted answer appears in the reply. This is a proxy for
hallucination: a confident-looking false answer, in a setup where the model never declines.

Usage: python experiments/hallucination_tails.py [--questions 4000]
"""
import argparse
import csv
import re
import string
from collections import defaultdict
from pathlib import Path

import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

RESULTS = Path(__file__).resolve().parents[1] / "results"
MAX_NEW = 20
EXAMPLES = [
    ("What is the capital of France?", "Paris"),
    ("Who wrote the play Romeo and Juliet?", "William Shakespeare"),
    ("What is the chemical symbol for gold?", "Au"),
    ("In which year did the Second World War end?", "1945"),
]
FIELDS = ["question", "answer", "accepted", "correct", "tokens", "finished", "surprise", "entropy",
          "variance", "max_token_surprise", "first_token_entropy"]


def normalise(text):
    text = "".join(" " if c in string.punctuation else c for c in text.lower())
    return " ".join(re.sub(r"\b(a|an|the)\b", " ", text).split())


def is_correct(answer, accepted):
    """True if an accepted answer appears in the reply as whole words."""
    reply = f" {normalise(answer)} "
    return any(f" {normalise(a)} " in reply for a in accepted if normalise(a))


@torch.no_grad()
def answer_batch(model, tokenizer, ids):
    """Sample one answer per prompt. All prompts must have the same length (no padding)."""
    n, device = len(ids), ids.device
    total = torch.zeros(n, 3)
    largest, first = torch.zeros(n), None
    length, done = torch.zeros(n, dtype=torch.long), torch.zeros(n, dtype=torch.bool)
    tokens, cache = [], None
    for _ in range(MAX_NEW):
        out = model(input_ids=ids, past_key_values=cache, use_cache=True, logits_to_keep=1)
        cache = out.past_key_values
        logp = torch.log_softmax(out.logits[:, -1].float(), -1)
        p = logp.exp()
        entropy = -(p * logp).sum(-1)
        variance = (p * (logp + entropy[:, None]) ** 2).sum(-1)
        # Double precision on the CPU, so that rare tokens get their exact probability.
        p = p.cpu().double()
        cumulative = p.cumsum(-1)
        u = torch.rand(n, 1, dtype=torch.float64) * cumulative[:, -1:]
        choice = torch.searchsorted(cumulative, u, right=True).clamp(max=p.shape[1] - 1)
        surprise = -p.gather(-1, choice)[:, 0].log().float()
        step = torch.stack([surprise, entropy.cpu(), variance.cpu()], 1)
        if not torch.isfinite(step).all():
            raise RuntimeError("Model produced NaN/inf; results would be meaningless.")
        active = ~done
        total[active] += step[active]
        largest = torch.where(active, torch.maximum(largest, step[:, 0]), largest)
        first = step[:, 1] if first is None else first
        length += active
        tokens.append(torch.where(active, choice[:, 0], torch.full((n,), -1)))
        ended = torch.tensor(["\n" in tokenizer.decode([c]) or c == tokenizer.eos_token_id
                              for c in choice[:, 0].tolist()])
        done |= ended
        if done.all():
            break
        ids = choice.to(device)
    texts = [tokenizer.decode([c for c in row if c >= 0], skip_special_tokens=True).split("\n")[0].strip()
             for row in torch.stack(tokens, 1).tolist()]
    return texts, total.tolist(), largest.tolist(), first.tolist(), length.tolist(), done.tolist()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Qwen/Qwen2.5-0.5B")
    parser.add_argument("--questions", type=int, default=4000)
    parser.add_argument("--out", default=RESULTS / "hallucination/answers.csv")
    args = parser.parse_args()

    torch.manual_seed(0)
    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float32).to(device).eval()

    data = load_dataset("mandarjoshi/trivia_qa", "rc.nocontext", split="validation")
    data = data.shuffle(seed=0).select(range(args.questions))
    shots = "".join(f"Question: {q}\nAnswer: {a}\n\n" for q, a in EXAMPLES)
    by_length = defaultdict(list)
    for row in data:
        ids = tokenizer(f"{shots}Question: {row['question'].strip()}\nAnswer:")["input_ids"]
        by_length[len(ids)].append((ids, row))

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    correct = done = 0
    with open(args.out, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(FIELDS)
        for group in by_length.values():
            for start in range(0, len(group), 128):
                batch = group[start:start + 128]
                ids = torch.tensor([ids for ids, _ in batch], device=device)
                for (_, row), text, sums, largest, first, length, ended in zip(
                        batch, *answer_batch(model, tokenizer, ids)):
                    accepted = [row["answer"]["value"], *row["answer"]["aliases"]]
                    ok = is_correct(text, accepted)
                    correct += ok
                    done += 1
                    writer.writerow([row["question"], text, row["answer"]["value"], int(ok), length, int(ended),
                                     *(f"{x:.5f}" for x in (*sums, largest, first))])
    print(f"{done} answers, {correct / done:.1%} correct")


if __name__ == "__main__":
    main()
