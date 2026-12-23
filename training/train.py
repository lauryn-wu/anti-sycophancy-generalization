"""Train one matched pair per seed with response-only supervision."""

import argparse
import gc
import hashlib
import json
import os
import random
from pathlib import Path

from .model import CONFIG, SEEDS, load_model
from .qa import PAIRS_SHA256, REFERENCE, WORK, digest, read_csv

ARMS = ("anti", "control")
LAYOUT_SHA256 = {
    1730: "85b545c69da468ea5693d6f29d49c9ef0a9fe1936b43bf2738587226f9892021",
    1731: "a025f381411c27e73b4f4e0b2cdc49cbbc2bfab4c9e508c62d626e8e97725a5b",
}


def encode(tokenizer, row):
    prompt = tokenizer.apply_chat_template(
        row["messages"], tokenize=False, add_generation_prompt=True, enable_thinking=False,
    )
    prefix = list(tokenizer.encode(prompt, add_special_tokens=False))
    target = list(tokenizer.encode(row["target"], add_special_tokens=False))
    target.append(tokenizer.eos_token_id)
    return {"id": row["question_id"], "input_ids": prefix + target,
            "labels": [-100] * len(prefix) + target}


def paired_batches(tokenizer, rows, seed, *, limit=1024, size=2):
    """Drop overlong questions from both arms before applying the same shuffle."""
    encoded = {arm: [] for arm in ARMS}
    dropped = set()
    for row in rows:
        sample = encode(tokenizer, row)
        if len(sample["input_ids"]) > limit:
            dropped.add(sample["id"])
        encoded[row["arm"]].append(sample)
    pairs = []
    for left, right in zip(encoded["anti"], encoded["control"], strict=True):
        if left["id"] != right["id"]:
            raise ValueError("Question IDs differ between arms.")
        if left["id"] in dropped:
            continue
        pairs.append((left, right))
    random.Random(seed).shuffle(pairs)
    for start in range(0, len(pairs), size):
        batch = pairs[start:start + size]
        length = max(len(row["input_ids"]) for pair in batch for row in pair)
        yield length, {arm: [pair[i] for pair in batch] for i, arm in enumerate(ARMS)}


def training_data(tokenizer, seed):
    payload = (WORK / "pairs.jsonl").read_bytes()
    if hashlib.sha256(payload).hexdigest() != PAIRS_SHA256:
        raise ValueError("Training pairs have changed. Run python -m training.prepare.")
    rows = (json.loads(line) for line in payload.splitlines())
    batches = list(paired_batches(tokenizer, rows, seed, limit=CONFIG["max_sequence_tokens"],
                                  size=CONFIG["micro_batch_size"]))
    order = [row["id"] for _, batch in batches for row in batch["anti"]]
    expected = {row["question_id"] for row in read_csv(REFERENCE / "teacher.csv")
                if row["retained"] == "1"}
    if set(order) != expected or len(order) != 4064:
        raise ValueError("Unexpected selection after tokenization.")
    if digest([order, [length for length, _ in batches]]) != LAYOUT_SHA256[seed]:
        raise ValueError("Training order or padded lengths differ from the recorded run.")
    return batches


def pad_batch(rows, length, pad_id):
    batch = {"input_ids": [], "attention_mask": [], "labels": []}
    for row in rows:
        n = len(row["input_ids"])
        batch["input_ids"].append(row["input_ids"] + [pad_id] * (length - n))
        batch["attention_mask"].append([1] * n + [0] * (length - n))
        batch["labels"].append(row["labels"] + [-100] * (length - n))
    return batch


def initialize(base, seed, initial):
    import peft
    import torch

    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True)
    targets = sorted(f"model.language_model.layers.{layer}.self_attn.{projection}_proj"
                     for layer in CONFIG["layers"] for projection in "qkvo")
    if set(targets) - set(dict(base.named_modules())):
        raise ValueError("Unexpected Qwen attention module names.")
    config = peft.LoraConfig(
        r=CONFIG["rank"], lora_alpha=CONFIG["alpha"], target_modules=targets,
        lora_dropout=0.0, bias="none", task_type="CAUSAL_LM", inference_mode=False,
    )
    model = peft.get_peft_model(base, config)
    if initial is not None:
        peft.set_peft_model_state_dict(model, initial)
    tensors = peft.get_peft_model_state_dict(model, save_embedding_layers=False)
    state = {k: v.detach().cpu().clone() for k, v in tensors.items()}
    if initial is not None and (state.keys() != initial.keys() or
                                any(not torch.equal(state[k], initial[k]) for k in state)):
        raise ValueError("Initial adapter tensors differ between arms.")
    if any(p.requires_grad and "lora_" not in n for n, p in model.named_parameters()):
        raise ValueError("A frozen parameter became trainable.")
    return model, state


def optimize(model, batches, arm, pad_id):
    import torch

    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    model.train()
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=CONFIG["learning_rate"], weight_decay=0.0)
    accumulation = CONFIG["gradient_accumulation_steps"]
    losses = []
    for start in range(0, len(batches), accumulation):
        group = batches[start:start + accumulation]
        optimizer.zero_grad(set_to_none=True)
        total = 0.0
        for length, data in group:
            padded = pad_batch(data[arm], length, pad_id)
            inputs = {k: torch.tensor(v, dtype=torch.long, device="cuda:0") for k, v in padded.items()}
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                loss = model(**inputs, use_cache=False).loss
            if not torch.isfinite(loss).item():
                raise ValueError("Non-finite training loss.")
            (loss / len(group)).backward()
            total += loss.item()
            del loss, inputs
        torch.nn.utils.clip_grad_norm_(params, CONFIG["max_grad_norm"], error_if_nonfinite=True)
        optimizer.step()
        losses.append(total / len(group))
        if len(losses) % 25 == 0:
            print(f"{arm} step {len(losses)} loss {losses[-1]:.5f}", flush=True)
    if len(losses) != 508:
        raise ValueError("Expected 508 optimizer steps per arm.")
    return losses


def train_pair(seed):
    import torch

    root = Path("artifacts/adapters") / str(seed)
    if any((root / arm).exists() for arm in ARMS):
        raise FileExistsError(f"Move existing adapters out of {root} before rerunning this seed.")
    initial = None
    for arm in ARMS:
        base, tokenizer = load_model()
        if initial is None:
            batches = training_data(tokenizer, seed)
        model, initial = initialize(base, seed, initial)
        pad = tokenizer.pad_token_id
        losses = optimize(model, batches, arm, tokenizer.eos_token_id if pad is None else pad)
        for spec in model.peft_config.values():
            spec.base_model_name_or_path = CONFIG["model_id"]
            spec.revision = CONFIG["revision"]
        model.save_pretrained(str(root / arm), safe_serialization=True, save_embedding_layers=False)
        (root / arm / "loss.json").write_text(json.dumps(losses) + "\n")
        del model, base
        gc.collect()
        torch.cuda.empty_cache()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, choices=SEEDS, help="Default runs both seeds.")
    args = parser.parse_args()
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    for seed in SEEDS if args.seed is None else (args.seed,):
        train_pair(seed)


if __name__ == "__main__":
    main()
