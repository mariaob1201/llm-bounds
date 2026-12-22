"""Step 1: ask an LLM every question and save 1 (correct) or 0 (wrong) for each.

The model answers by whichever option letter it gives the highest next-token
probability, so results are deterministic (no sampling).

Usage: python warm_up/score_llm.py [--model Qwen/Qwen2.5-0.5B-Instruct]
"""
import argparse
import csv
from pathlib import Path

import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

RESULTS = Path(__file__).resolve().parents[1] / "results"
LETTERS = "ABCDE"


def load_tasks():
    """Return {task: [(question, options, index of correct option), ...]}."""
    sst2 = load_dataset("stanfordnlp/sst2", split="validation")
    arc = load_dataset("allenai/ai2_arc", "ARC-Easy", split="test")
    return {
        "sst2": [
            (f"What is the sentiment of this movie review?\n{r['sentence'].strip()}",
             ["negative", "positive"], r["label"])
            for r in sst2
        ],
        "arc_easy": [
            (r["question"], r["choices"]["text"], r["choices"]["label"].index(r["answerKey"]))
            for r in arc
        ],
    }


def make_prompt(tokenizer, question, options):
    lines = [f"{letter}. {text}" for letter, text in zip(LETTERS, options)]
    content = "\n".join([question, *lines, "Answer with the letter only."])
    return tokenizer.apply_chat_template(
        [{"role": "user", "content": content}], tokenize=False, add_generation_prompt=True
    )


@torch.no_grad()
def score(model, tokenizer, items, batch_size=32):
    letter_ids = [tokenizer.encode(c, add_special_tokens=False)[0] for c in LETTERS]
    prompts = [make_prompt(tokenizer, q, opts) for q, opts, _ in items]
    correct = [0] * len(items)
    # Batch prompts of similar length together to minimise padding.
    order = sorted(range(len(items)), key=lambda i: len(prompts[i]))
    for start in range(0, len(order), batch_size):
        idx = order[start:start + batch_size]
        batch = tokenizer([prompts[i] for i in idx], return_tensors="pt", padding=True).to(model.device)
        # Right padding: left padding gives NaN logits on Apple GPUs (MPS) in torch 2.8.
        hidden = model.model(**batch).last_hidden_state
        last = batch["attention_mask"].sum(1) - 1
        final = hidden[torch.arange(len(idx), device=model.device), last]
        logits = model.lm_head(final)[:, letter_ids].float().cpu()
        if not torch.isfinite(logits).all():
            raise RuntimeError("Model produced NaN/inf logits; scores would be meaningless.")
        for row, i in zip(logits, idx):
            _, options, answer = items[i]
            correct[i] = int(row[:len(options)].argmax().item() == answer)
    return correct


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--out", default=RESULTS / "scores.csv")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(args.model, padding_side="right")
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float32).to(device).eval()

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["model", "task", "item", "correct"])
        for task, items in load_tasks().items():
            correct = score(model, tokenizer, items)
            writer.writerows([args.model, task, i, c] for i, c in enumerate(correct))
            print(f"{task}: {len(correct)} questions, accuracy {sum(correct) / len(correct):.3f}")


if __name__ == "__main__":
    main()
