"""How heavy is the tail of an LLM's surprise, -log p(token)?

Each human text is cut into a prompt and a continuation. We measure surprise on
  human    : the real continuation
  model    : the model's own continuation (plain sampling, temperature 1)
  expected : the exact tail under the model's own probabilities, averaged over
             the positions of the human continuation (no sampling noise)

For "model" and "expected", P(surprise >= t) <= V exp(-t), with V tokens in the
vocabulary. Nothing guarantees this for "human".

Usage: python surprise_tails.py [--passages 500]
"""
import argparse
import time
from pathlib import Path

import numpy as np
import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

PROMPT, CONT = 64, 192  # tokens
BIN, N_BINS = 0.25, 240  # surprise histogram: 0 to 60 nats
SOURCES = {
    "news": (("abisee/cnn_dailymail", "3.0.0"), "test", "article"),
    "reviews": (("stanfordnlp/imdb",), "test", "text"),
}


def human_tokens(tokenizer, source, n):
    """The first PROMPT + CONT tokens of n long-enough texts (so no padding is needed)."""
    args, split, field = SOURCES[source]
    rows = []
    for row in load_dataset(*args, split=split, streaming=True).shuffle(seed=0, buffer_size=5000):
        ids = tokenizer(row[field].replace("<br />", "\n"), add_special_tokens=False)["input_ids"]
        if len(ids) >= PROMPT + CONT:
            rows.append(ids[:PROMPT + CONT])
            if len(rows) == n:
                return torch.tensor(rows)
    raise RuntimeError(f"{source}: only {len(rows)} texts are long enough")


@torch.no_grad()
def sample(model, prompts):
    """Continue the prompts by sampling from the full distribution (no top-k or top-p)."""
    ids, cache, new = prompts, None, []
    for _ in range(CONT):
        out = model(input_ids=ids, past_key_values=cache, use_cache=True, logits_to_keep=1)
        cache = out.past_key_values
        # Exact sampling (exponential race). Two uniforms are combined so that very
        # small values, which decide when a rare token wins, are not rounded away.
        logits = out.logits[:, -1].float()
        u = torch.rand_like(logits) + torch.rand_like(logits) * 2.0 ** -24
        race = -torch.log1p(-u.clamp(1e-37, 1 - 2.0 ** -24))
        ids = (logits - torch.log(race)).argmax(-1, keepdim=True)
        new.append(ids)
    return torch.cat([prompts, *new], dim=1)


@torch.no_grad()
def measure(model, ids):
    """Surprise, expected surprise (entropy) and expected surprise histogram."""
    hidden = model.model(input_ids=ids).last_hidden_state[:, PROMPT - 1:-1]
    logp = torch.log_softmax(model.lm_head(hidden).float(), dim=-1)
    surprise = -logp.gather(-1, ids[:, PROMPT:, None])[..., 0]
    if not torch.isfinite(surprise).all():
        raise RuntimeError("Model produced NaN/inf; results would be meaningless.")
    p = logp.exp()
    entropy = -(p * logp).sum(-1)
    bins = (-logp / BIN).long().clamp(0, N_BINS - 1)
    hist = torch.zeros(*ids[:, PROMPT:].shape, N_BINS, device=ids.device).scatter_add_(-1, bins, p)
    return surprise.cpu().numpy(), entropy.cpu().numpy(), hist.sum(1).cpu().numpy()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Qwen/Qwen2.5-0.5B")
    parser.add_argument("--passages", type=int, default=500, help="texts per source")
    parser.add_argument("--out", default="results/surprise/measurements.npz")
    args = parser.parse_args()

    torch.manual_seed(0)
    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float32).to(device).eval()

    results = {"vocab": model.config.vocab_size, "bin": BIN}
    for source in SOURCES:
        start = time.time()
        human = human_tokens(tokenizer, source, args.passages).to(device)
        loaded = time.time()
        own = torch.cat([sample(model, batch[:, :PROMPT]) for batch in human.split(125)])
        sampled = time.time()
        for kind, ids in (("human", human), ("model", own)):
            parts = [measure(model, batch) for batch in ids.split(8)]
            for name, values in zip(("surprise", "entropy", "expected"), zip(*parts)):
                results[f"{source}_{kind}_{name}"] = np.concatenate(values)
            print(f"{source} {kind}: mean surprise {results[f'{source}_{kind}_surprise'].mean():.3f}, "
                  f"mean expected {results[f'{source}_{kind}_entropy'].mean():.3f}")
        print(f"  load {loaded - start:.0f}s, sample {sampled - loaded:.0f}s, measure {time.time() - sampled:.0f}s")
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, **results)


if __name__ == "__main__":
    main()
