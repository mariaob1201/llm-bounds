"""Step 1 for MMLU-Pro: turn published model answers into 1 (correct) / 0 (wrong).

Uses the per-question outputs released by the benchmark's authors, so no LLM has
to be run: https://github.com/TIGER-AI-Lab/MMLU-Pro/tree/main/eval_results
A reply with no recognisable answer counts as wrong (the authors' own script
replaces it with a random guess, so their numbers can be slightly higher).

Usage: python warm_up/score_mmlu_pro.py
"""
import csv
import io
import json
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from datasets import load_dataset

BASE = "https://raw.githubusercontent.com/TIGER-AI-Lab/MMLU-Pro/main/eval_results/"
MODELS = {
    "Gemini 3.1 Pro": "model_outputs_gemini-3.1-pro_5-shots.zip",
    "Claude 3.5 Sonnet (Oct 2024)": "model_outputs_claude-3-5-sonnet-20241022_5shots.json.zip",
    "GPT-4o (Aug 2024)": "model_outputs_gpt-4o-2024-08-06_5shots.zip",
    "Llama 3.1 70B Instruct": "model_outputs_Meta-Llama-3_1-70B-Instruct_5shots.zip",
    "Llama 3.1 8B Instruct": "model_outputs_Meta-Llama-3_1-8B-Instruct_5shots.zip",
    "Llama 2 7B": "model_outputs_Llama-2-7b-hf_5shots.zip",
}
OUT = Path(__file__).resolve().parents[1] / "results/mmlu_pro/scores.csv"


def download(filename):
    """Return the list of answered questions; some models use one file per subject."""
    with urllib.request.urlopen(BASE + filename, timeout=120) as response:
        archive = zipfile.ZipFile(io.BytesIO(response.read()))
    entries = []
    for name in archive.namelist():
        if name.endswith(".json") and "__MACOSX" not in name:
            data = json.loads(archive.read(name))
            if isinstance(data, list):  # skip summary files
                entries += data
    return entries


def main():
    official = {r["question_id"]: r for r in load_dataset("TIGER-Lab/MMLU-Pro", split="test")}
    with ThreadPoolExecutor(len(MODELS)) as pool:
        outputs = dict(zip(MODELS, pool.map(download, MODELS.values())))

    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["model", "task", "item", "correct"])
        for model, entries in outputs.items():
            seen, changed, blank, n_correct = set(), 0, 0, 0
            for e in entries:
                qid = e["question_id"]
                ref = official.get(qid)
                if qid in seen:
                    raise ValueError(f"{model}: question {qid} appears twice")
                if ref is None or ref["question"] != e["question"] or ref["options"] != e["options"]:
                    changed += 1  # the dataset was revised after this model was run
                    continue
                seen.add(qid)
                blank += e["pred"] is None
                correct = int(e["pred"] == ref["answer"])
                n_correct += correct
                writer.writerow([model, ref["category"], qid, correct])
            print(f"{model}: accuracy {n_correct / len(seen):.3f} on {len(seen)} questions "
                  f"({len(official) - len(seen)} of {len(official)} not used, "
                  f"{changed} because the question changed; {blank} blank answers)")


if __name__ == "__main__":
    main()
