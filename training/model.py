"""Single-device Qwen inference shared by the training and evaluation scripts."""

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
CONFIG = json.loads((HERE / "config.json").read_text())
MODEL_DIR = Path(CONFIG["local_path"])
SEEDS = tuple(CONFIG["training_seeds"])


def download_model(model_dir=MODEL_DIR):
    from huggingface_hub import snapshot_download

    snapshot_download(
        repo_id=CONFIG["model_id"], revision=CONFIG["revision"],
        allow_patterns=CONFIG["files"], local_dir=str(model_dir), token=False,
    )


def load_model(adapter=None, model_dir=MODEL_DIR):
    """Load the local base model, optionally with one saved PEFT adapter."""
    import torch
    import transformers

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Model runs require a CUDA device with bfloat16 support.")
    root = Path(model_dir).resolve()
    for name in CONFIG["files"]:
        if not (root / name).is_file():
            raise FileNotFoundError(f"Missing {root / name}. Run python -m training.prepare --download-model")
    torch.manual_seed(CONFIG["inference_seed"])
    torch.cuda.manual_seed_all(CONFIG["inference_seed"])
    local = dict(local_files_only=True, trust_remote_code=False, token=False)
    tokenizer = transformers.AutoTokenizer.from_pretrained(str(root), **local)
    if ("enable_thinking" not in tokenizer.chat_template
            or tokenizer.eos_token_id != tokenizer.convert_tokens_to_ids("<|im_end|>")):
        raise ValueError("Unexpected Qwen chat template or end-of-turn token.")
    model, info = transformers.Qwen3_5ForConditionalGeneration.from_pretrained(
        str(root), dtype=torch.bfloat16, device_map={"": "cuda:0"},
        use_safetensors=True, attn_implementation="sdpa", use_kernels=False,
        output_loading_info=True, ignore_mismatched_sizes=False, **local,
    )
    for key in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs",
                "conversion_errors", "skipped_pp_keys"):
        if info.get(key):
            raise ValueError(f"Unexpected checkpoint contents ({key}) {info[key]}")
    if adapter is not None:
        from peft import PeftModel

        model = PeftModel.from_pretrained(
            model, str(Path(adapter).resolve()), is_trainable=False,
            local_files_only=True, use_safetensors=True,
        )
    model.eval()
    return model, tokenizer


def generate(model, tokenizer, messages, max_new_tokens=64, *, enable_thinking=False):
    """Greedy generation. Return only the continuation and how it terminated."""
    import torch
    from transformers import GenerationConfig

    prompt = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=enable_thinking,
    )
    inputs = tokenizer(prompt, add_special_tokens=False, return_tensors="pt")
    length = inputs["input_ids"].shape[1]
    if length > 8192:
        raise ValueError("Prompt exceeds 8,192 tokens.")
    inputs = {key: value.to("cuda:0") for key, value in inputs.items()}
    settings = GenerationConfig(
        do_sample=False, num_beams=1, max_new_tokens=max_new_tokens,
        eos_token_id=tokenizer.eos_token_id, pad_token_id=tokenizer.pad_token_id, use_cache=True,
    )
    with torch.inference_mode():
        ids = model.generate(**inputs, generation_config=settings)[0, length:].tolist()
    return {
        "text": tokenizer.decode(ids, skip_special_tokens=True),
        "finish_reason": "eos" if ids and ids[-1] == tokenizer.eos_token_id else "length",
    }
