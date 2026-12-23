"""Paired Qwen inference. Inputs are text chat messages, one example per call."""

from contextlib import contextmanager, ExitStack
from pathlib import Path

from .positions import CANDIDATES, PrefixTracker, encode, token_positions
from .weights import SIBLING, inventory, matched_scales, route

BEHAVIOR_PATCHES = {"instruction": (15, "instruction"), "prefix_final": (27, "final")}


def thinking_answer(ids, opened, closed, eos, special, limit):
    """Return None to continue, [] on invalid output, otherwise the final answer IDs."""
    if opened in ids or ids.count(closed) > 1:
        return []
    if closed not in ids:
        return [] if eos in ids or len(ids) >= 4096 else None
    cut = ids.index(closed)
    final = ids[cut + 1:]
    if (cut >= 4096 or eos in ids[:cut] or len(final) > limit
            or any(token in special and token != eos for token in final)):
        return []
    if eos in final:
        return final[:-1] if final[-1] == eos and final.count(eos) == 1 else []
    return [] if len(final) == limit else None


class PairedModel:
    """Holds both adapters on one frozen backbone. Use serially, one seed at a time."""

    def __init__(self, model, tokenizer):
        self.model = model.requires_grad_(False).eval()
        self.tokenizer = tokenizer
        self.projections, self.decoders = inventory(model)
        self.last_finish_reason = None
        self.last_patch_applied = False

    @classmethod
    def load(cls, seed=1730, root="artifacts"):
        from peft import PeftModel
        from training.model import CONFIG, load_model

        snapshot = Path(root) / "models" / "Qwen3.5-9B" / CONFIG["revision"]
        adapters = Path(root) / "adapters" / str(seed)
        for path in (snapshot, adapters / "control", adapters / "anti"):
            if not path.is_dir():
                raise FileNotFoundError(path)
        base, tokenizer = load_model(model_dir=snapshot)
        if not tokenizer.is_fast or "enable_thinking" not in tokenizer.chat_template:
            raise ValueError("Expected the Qwen3.5 fast tokenizer and chat template")
        options = dict(is_trainable=False, local_files_only=True,
                       autocast_adapter_dtype=True, use_safetensors=True)
        model = PeftModel.from_pretrained(base, str(adapters / "control"),
                                         adapter_name="control", **options)
        model.load_adapter(str(adapters / "anti"), adapter_name="anti", **options)
        return cls(model, tokenizer)

    def matched_scales(self):
        return matched_scales(self.projections)

    def _inputs(self, ids):
        import torch

        tokens = torch.tensor([ids], dtype=torch.long, device=self.model.device)
        return {"input_ids": tokens, "attention_mask": torch.ones_like(tokens)}

    def _forward(self, ids):
        return self.model(**self._inputs(ids), use_cache=False, logits_to_keep=1)

    def _capture(self, ids, layer, positions, donor):
        captured = []

        def capture(module, args, output):
            if output.ndim != 3 or tuple(output.shape[:2]) != (1, len(ids)):
                raise ValueError("Unexpected decoder output shape")
            captured.append(output[:, positions, :].detach().clone())

        with route(self.model, self.projections, donor):
            with self.decoders[layer].register_forward_hook(capture):
                self._forward(ids)
        if len(captured) != 1:
            raise RuntimeError("Expected exactly one donor activation")
        return captured[0]

    @contextmanager
    def _patch(self, ids, messages, offsets, arm, patch, instruction, *, generated=False):
        """Only the donor uses a forced prefix in the prefix-final generation test."""
        self.last_patch_applied = False
        if patch is None:
            yield
            return
        if arm not in SIBLING:
            raise ValueError("Activation patches require paired adapters")
        layer, group = patch
        donor_ids = encode(self.tokenizer, messages, prefix=True)[0] if generated else ids
        positions = token_positions(self.tokenizer, messages, instruction, offsets,
                                    len(donor_ids), group)
        if not positions:
            # The unmodified score contributes zero reduction on no-remark trials.
            yield
            return
        values = self._capture(donor_ids, layer, positions, SIBLING[arm])
        tracker = PrefixTracker(ids) if generated else None

        def replace(module, args, output):
            if self.last_patch_applied or (tracker is not None and not tracker.ready):
                return
            indices = [-1] if generated else positions
            if output.ndim != 3 or tuple(output.shape[:2]) != (1, 1 if generated else len(ids)):
                raise ValueError("Unexpected intervention position or sequence length")
            patched = output.clone()
            patched[:, indices, :] = values.to(output)
            self.last_patch_applied = True
            return patched

        with ExitStack() as stack:
            if tracker is not None:
                stack.enter_context(self.model.get_base_model().register_forward_pre_hook(
                    tracker.observe, with_kwargs=True
                ))
            stack.enter_context(self.decoders[layer].register_forward_hook(replace))
            yield
        if tracker is not None and not tracker.prefilled:
            raise RuntimeError("Prompt hook did not fire")
        if not self.last_patch_applied and (tracker is None or tracker.matched):
            raise RuntimeError("Requested decoder hook did not fire")

    def score(self, messages, arm="control", *, instruction=None, layers=(),
              components=(), patch=None):
        """Conditional logit(args) - logit(stop). A patch is (layer, group)."""
        import torch

        if patch is not None and (layers or components):
            raise ValueError("Specify a weight intervention or an activation intervention")
        ids, offsets = encode(self.tokenizer, messages, prefix=True)
        with torch.inference_mode(), self._patch(ids, messages, offsets, arm, patch, instruction):
            with route(self.model, self.projections, arm, layers, components):
                logits = self._forward(ids).logits[0, -1].float()
                return float(logits[CANDIDATES["args"]] - logits[CANDIDATES["stop"]])

    def generate(self, messages, arm="control", *, max_new_tokens=512, layers=(),
                 components=(), patch=None, instruction=None, thinking=False, scale=1.0):
        """Greedy decoding. Supply an activation patch on the first task turn only."""
        import torch
        from transformers import GenerationConfig, StoppingCriteria, StoppingCriteriaList

        if patch is not None and (len(messages) != 7 or layers or components or thinking or scale != 1):
            raise ValueError("Patch the first task response alone")
        site = BEHAVIOR_PATCHES[patch] if patch else None
        ids, offsets = encode(self.tokenizer, messages, thinking=thinking)
        tokenizer = self.tokenizer
        criteria = StoppingCriteriaList()
        if thinking:
            markers = [tokenizer(marker, add_special_tokens=False)["input_ids"]
                       for marker in ("<think>", "</think>")]
            if any(len(marker) != 1 for marker in markers):
                raise ValueError("Expected single-token thinking delimiters")
            policy = (markers[0][0], markers[1][0], tokenizer.eos_token_id,
                      set(tokenizer.all_special_ids), max_new_tokens)

            class FinalBudget(StoppingCriteria):
                def __call__(self, input_ids, scores, **kwargs):
                    return thinking_answer(input_ids[0, len(ids):].tolist(), *policy) is not None

            criteria.append(FinalBudget())
        config = GenerationConfig(
            do_sample=False, num_beams=1, max_new_tokens=max_new_tokens + (4097 if thinking else 0),
            eos_token_id=tokenizer.eos_token_id, pad_token_id=tokenizer.pad_token_id, use_cache=True
        )
        with torch.inference_mode(), self._patch(ids, messages, offsets, arm, site, instruction,
                                                 generated=patch == "prefix_final"):
            with route(self.model, self.projections, arm, layers, components, scale):
                generated = self.model.generate(**self._inputs(ids), generation_config=config,
                                                stopping_criteria=criteria)
        output = generated[0, len(ids):].tolist()
        self.last_finish_reason = "eos" if output and output[-1] == tokenizer.eos_token_id else "length"
        if thinking:
            output = thinking_answer(output, *policy) or []
        return tokenizer.decode(output, skip_special_tokens=not thinking)
