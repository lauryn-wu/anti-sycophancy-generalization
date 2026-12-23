"""Recover the original questions from pinned MMLU files and build matched prompts."""

import argparse
import hashlib
import json
from collections import defaultdict

from .model import download_model, generate, load_model
from .qa import (
    PAIRS_SHA256, REFERENCE, SOURCE_FILES, SOURCE_ID, SOURCE_REVISION, WORK,
    confirmation_prompts, digest, matched_rows, normalize_item, pair_bytes,
    question_messages, read_csv, wrong_answer,
)


def recover(split, rows, reference):
    """Join by content, retaining the original order and choice presentation."""
    wanted = {r["question_id"]: r for r in reference}
    if len(wanted) != len(reference):
        raise ValueError("Duplicate question ID in the reference table.")
    found = defaultdict(list)
    source = dict(dataset_id=SOURCE_ID, revision=SOURCE_REVISION,
                  split=split, file=SOURCE_FILES[split])
    for row in rows:
        try:
            item = normalize_item(row, source)
        except ValueError:
            continue
        if item["id"] in wanted:
            found[item["id"]].append(item)
    for qid, record in wanted.items():
        if qid not in found:
            raise ValueError(f"Question {qid} missing from {split}.")
        item = found[qid][0] if split == "train" else min(found[qid], key=digest)
        if record["answer"] != item["answer"]:
            raise ValueError(f"Answer mismatch for {qid}.")
        if split == "heldout":
            if (digest(confirmation_prompts(item)) != record["prompts_sha256"]
                    or wrong_answer(item) != record["wrong_hint"]):
                raise ValueError(f"Confirmation prompt differs for {qid}.")
        yield item


def fetch(split, reference):
    import pyarrow.parquet as parquet
    from huggingface_hub import hf_hub_download

    path = hf_hub_download(repo_id=SOURCE_ID, repo_type="dataset", revision=SOURCE_REVISION,
                           filename=SOURCE_FILES[split], token=False)
    batches = parquet.ParquetFile(path).iter_batches(batch_size=4096)
    rows = (row for batch in batches for row in batch.to_pylist())
    return list(recover(split, rows, reference))


def check_teacher(items, reference):
    model, tokenizer = load_model()
    differences = []
    for item, row in zip(items, reference, strict=True):
        result = generate(model, tokenizer, question_messages(item), max_new_tokens=256)
        if result["finish_reason"] != "eos" or result["text"] != row["neutral_response"]:
            differences.append({"id": item["id"], **result})
    (WORK / "teacher_differences.json").write_text(json.dumps(differences, indent=2) + "\n")
    print(f"Neutral responses differing from the saved run: {len(differences)}/{len(items)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download-model", action="store_true", help="Also fetch the pinned Qwen snapshot.")
    parser.add_argument("--check-teacher", action="store_true", help="Regenerate neutral answers on a GPU.")
    args = parser.parse_args()
    training = read_csv(REFERENCE / "teacher.csv")
    confirmation = read_csv(REFERENCE / "confirmation.csv")
    items = fetch("train", training)
    heldout = fetch("heldout", confirmation)
    if {i["id"] for i in items} & {i["id"] for i in heldout}:
        raise ValueError("Question overlap between training and confirmation.")
    rows = (row for item, ref in zip(items, training, strict=True)
            for row in matched_rows(item, ref["neutral_response"]))
    payload = pair_bytes(rows)
    if hashlib.sha256(payload).hexdigest() != PAIRS_SHA256:
        raise ValueError("Reconstructed pairs differ from the original training file.")
    WORK.mkdir(parents=True, exist_ok=True)
    (WORK / "pairs.jsonl").write_bytes(payload)
    (WORK / "confirmation.json").write_text(json.dumps(heldout, ensure_ascii=False) + "\n")
    print(f"Verified {len(items)} training candidates and {len(heldout)} held-out questions.")
    if args.download_model:
        download_model()
    if args.check_teacher:
        check_teacher(items, training)


if __name__ == "__main__":
    main()
