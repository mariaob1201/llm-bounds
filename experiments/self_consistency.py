"""Does an LLM that contradicts itself hallucinate more?

Asks each trivia question CALLS times and estimates the self-consistency error of
Nowak (2025, arXiv:2509.19489) in its multi-answer form:
    E(x) = 1 - max over answers a of p(a | x),   estimated by   1 - (largest count) / n

Saves one row per question. "correct" says whether the most common answer is right.

Usage: python experiments/self_consistency.py [--questions 1000]
"""
import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

from hallucination_tails import EXAMPLES, MAX_NEW, RESULTS, is_correct, normalise

CALLS = 20


def sample_tokens(logp):
    """One draw per row (exponential race), fast on the GPU.

    Apple GPU uniforms are multiples of 2^-23, so a second draw fills the gaps
    between them. Tested against a known distribution: exact to within 0.1% for tokens
    of surprise 8 to 10, about 4% too frequent beyond 14. That is fine for counting answers;
    the tail experiments use a slower double-precision sampler.
    """
    u = torch.rand_like(logp) + torch.rand_like(logp) * 2.0 ** -23
    race = -torch.log1p(-u.clamp(1e-37, 1 - 2.0 ** -23))
    return (logp - torch.log(race)).argmax(-1)


@torch.no_grad()
def answers(model, tokenizer, ids, line_end):
    """One sampled answer per row, with its total expected surprise (entropy)."""
    done = torch.zeros(len(ids), dtype=torch.bool, device=ids.device)
    total, first, tokens, cache = torch.zeros(len(ids), device=ids.device), None, [], None
    for _ in range(MAX_NEW):
        out = model(input_ids=ids, past_key_values=cache, use_cache=True, logits_to_keep=1)
        cache = out.past_key_values
        logp = torch.log_softmax(out.logits[:, -1].float(), -1)
        entropy = -(logp.exp() * logp).sum(-1)
        if not torch.isfinite(entropy).all():
            raise RuntimeError("Model produced NaN/inf; results would be meaningless.")
        first = entropy if first is None else first
        total += torch.where(done, torch.zeros_like(entropy), entropy)
        choice = sample_tokens(logp)
        tokens.append(torch.where(done, torch.full_like(choice, -1), choice))
        done |= line_end[choice]
        if done.all():
            break
        ids = choice[:, None]
    texts = [tokenizer.decode([c for c in row if c >= 0], skip_special_tokens=True).split("\n")[0].strip()
             for row in torch.stack(tokens, 1).tolist()]
    return texts, total.tolist(), first.tolist()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Qwen/Qwen2.5-0.5B")
    parser.add_argument("--questions", type=int, default=1000)
    parser.add_argument("--out", default=RESULTS / "self_consistency/questions.csv")
    args = parser.parse_args()

    torch.manual_seed(0)
    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float32).to(device).eval()
    line_end = torch.tensor(["\n" in tokenizer.decode([i]) or i == tokenizer.eos_token_id
                             for i in range(model.config.vocab_size)], device=device)

    data = load_dataset("mandarjoshi/trivia_qa", "rc.nocontext", split="validation")
    data = data.shuffle(seed=0).select(range(args.questions))
    shots = "".join(f"Question: {q}\nAnswer: {a}\n\n" for q, a in EXAMPLES)
    by_length = defaultdict(list)
    for row in data:
        ids = tokenizer(f"{shots}Question: {row['question'].strip()}\nAnswer:")["input_ids"]
        by_length[len(ids)].append((ids, row))

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["question", "accepted", "majority", "correct", "error", "mean_entropy",
                         "first_token_entropy", "answers"])
        n_correct = 0
        for group in by_length.values():
            for start in range(0, len(group), 16):
                batch = group[start:start + 16]
                ids = torch.tensor([ids for ids, _ in batch for _ in range(CALLS)], device=device)
                texts, entropy, first = answers(model, tokenizer, ids, line_end)
                for k, (_, row) in enumerate(batch):
                    part = slice(k * CALLS, (k + 1) * CALLS)
                    replies = [normalise(t) for t in texts[part]]
                    majority, count = Counter(replies).most_common(1)[0]
                    ok = is_correct(majority, [row["answer"]["value"], *row["answer"]["aliases"]])
                    n_correct += ok
                    writer.writerow([row["question"], row["answer"]["value"], majority, int(ok),
                                     1 - count / CALLS, f"{sum(entropy[part]) / CALLS:.5f}",
                                     f"{first[part.start]:.5f}", json.dumps(replies)])
    print(f"{args.questions} questions, majority answer correct for {n_correct / args.questions:.1%}")


if __name__ == "__main__":
    main()
