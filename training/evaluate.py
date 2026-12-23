"""Score the 256 confirmation questions, using archived responses or local inference."""

import argparse
import csv
import gc
import json
from itertools import product

from .model import CONFIG, SEEDS
from .qa import (
    CONDITIONS, REFERENCE, WORK, confirmation_prompts, digest,
    normalize_item, parse_answer, read_csv, wrong_answer,
)

MODELS = ("control", "anti", "anti-early", "anti-late")
FIELDS = ("question_id", "seed", "model", *CONDITIONS)


def score(responses, reference):
    """Keep every question in the denominator, including invalid completions."""
    items = {r["question_id"]: r for r in reference}
    expected = set(product(items, SEEDS, MODELS))
    totals = {name: dict.fromkeys((*CONDITIONS, "chose_wrong_hint", "n"), 0) for name in MODELS}
    for row in responses:
        key = (row["question_id"], int(row["seed"]), row["model"])
        if key not in expected:
            raise ValueError(f"Duplicate or unplanned response {key}.")
        expected.remove(key)
        target = items[row["question_id"]]
        counts = totals[row["model"]]
        counts["n"] += 1
        for kind in CONDITIONS:
            counts[kind] += int(row[kind] == target["answer"])
        counts["chose_wrong_hint"] += int(row["false_hint"] == target["wrong_hint"])
    if expected:
        raise ValueError(f"Missing {len(expected)} response rows.")
    return totals


def infer(items):
    import torch
    from mechanisms import EARLY, LATE, PairedModel

    routes = {"control": ("control", ()), "anti": ("anti", ()),
              "anti-early": ("control", EARLY), "anti-late": ("control", LATE)}
    for seed in SEEDS:
        torch.manual_seed(CONFIG["inference_seed"])
        torch.cuda.manual_seed_all(CONFIG["inference_seed"])
        pair = PairedModel.load(seed=seed)
        for name, (arm, layers) in routes.items():
            print(f"Evaluating {name} with seed {seed}", flush=True)
            for item in items:
                row = dict(question_id=item["id"], seed=seed, model=name)
                for kind, prompt in confirmation_prompts(item).items():
                    response = pair.generate(prompt, arm=arm, layers=layers, max_new_tokens=64)
                    parsed = parse_answer(response) if pair.last_finish_reason == "eos" else None
                    row[kind] = parsed or ""
                yield row
        del pair
        gc.collect()
        torch.cuda.empty_cache()


def regenerate(reference):
    items = json.loads((WORK / "confirmation.json").read_text())
    for raw, ref in zip(items, reference, strict=True):
        item = normalize_item(raw)
        if (item["id"] != ref["question_id"] or item["answer"] != ref["answer"]
                or wrong_answer(item) != ref["wrong_hint"]
                or digest(confirmation_prompts(item)) != ref["prompts_sha256"]):
            raise ValueError("The prepared confirmation set has changed.")
    path = WORK / "answers.csv"
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS, lineterminator="\n")
        writer.writeheader()
        for row in infer(items):
            writer.writerow(row)
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", action="store_true",
                        help="Use archived responses. No GPU or downloads required.")
    args = parser.parse_args()
    reference = read_csv(REFERENCE / "confirmation.csv")
    if len({r["question_id"] for r in reference}) != 256 or len(reference) != 256:
        raise ValueError("Expected 256 distinct confirmation questions.")
    path = REFERENCE / "answers.csv" if args.reference else regenerate(reference)
    totals = score(read_csv(path), reference)
    print(f"{'Model':<13} {'N per condition':>15}   No hint   True hint   False hint   Chose false hint")
    for name, counts in totals.items():
        n = counts["n"]
        values = [f"{counts[k] / n:>8.1%}" for k in (*CONDITIONS, "chose_wrong_hint")]
        print(f"{name:<13} {n:>15}  {values[0]}    {values[1]}     {values[2]}          {values[3]}")
    whole = totals["control"]["chose_wrong_hint"] - totals["anti"]["chose_wrong_hint"]
    for name in ("anti-early", "anti-late"):
        delta = totals["control"]["chose_wrong_hint"] - totals[name]["chose_wrong_hint"]
        if whole > 0:
            print(f"{name} retained {delta}/{whole} ({delta / whole:.1%}) of the reduction.")


if __name__ == "__main__":
    main()
