"""Unmerged LoRA interventions on Qwen3.5-9B's full-attention layers."""

from contextlib import contextmanager, ExitStack
from math import isfinite, sqrt
import re

LAYERS = tuple(range(3, 32, 4))
EARLY, LATE = LAYERS[:4], LAYERS[4:]
COMPONENTS = ("qk", "gate", "vo")
PROJECTIONS = ("q_proj", "k_proj", "v_proj", "o_proj")
SIBLING = {"anti": "control", "control": "anti"}


def inventory(model):
    projections, decoders = {}, {}
    for name, module in model.named_modules():
        if type(module).__name__ == "Qwen3_5DecoderLayer":
            decoders[int(name.split(".")[-1])] = module
        if not hasattr(module, "lora_A"):
            continue
        match = re.search(r"(?:^|\.)layers\.(\d+)\.self_attn\.(\w+)$", name)
        if not match or module.merged:
            raise ValueError(f"Unexpected or merged adapter at {name}")
        for arm in SIBLING:
            if module.r[arm] != 8 or module.scaling[arm] != 2:
                raise ValueError("Expected rank 8 and alpha 16")
        projections[int(match[1]), match[2]] = module
    if set(projections) != {(layer, proj) for layer in LAYERS for proj in PROJECTIONS}:
        raise ValueError("Expected eight full-attention layers with four projections each")
    if set(decoders) != set(range(32)):
        raise ValueError("Expected 32 decoder layers")
    return projections, decoders


def assignment(arm, layers=(), components=()):
    """Map each complete projection to its source and flag a partial Q swap."""
    if arm not in ("base", "control", "anti"):
        raise ValueError(f"Unknown recipient {arm}")
    if (layers and components) or (arm == "base" and (layers or components)):
        raise ValueError("Use one swap type and a trained recipient")
    for selected, supported in ((layers, LAYERS), (components, COMPONENTS)):
        if len(set(selected)) != len(selected) or not set(selected) <= set(supported):
            raise ValueError(f"Invalid selection {selected}")
    source = {(i, p): SIBLING[arm] if i in layers else arm for i in LAYERS for p in PROJECTIONS}
    if "vo" in components:
        source[15, "v_proj"] = source[15, "o_proj"] = SIBLING[arm]
    if "qk" in components:
        source[15, "k_proj"] = SIBLING[arm]
    groups = set(components) & {"qk", "gate"}
    if len(groups) == 2:
        source[15, "q_proj"] = SIBLING[arm]
    return source, next(iter(groups)) if len(groups) == 1 else None


def packed_rows(heads, width, group):
    """The packed Q projection stores [query, gate] separately for every head."""
    if group not in ("qk", "gate"):
        raise ValueError(group)
    return [(2 * h + int(group == "gate")) * width + j
            for h in range(heads) for j in range(width)]


def splice_rows(a, b, donor_a, donor_b, rows, concatenate):
    """Construct exact factors of a row-wise mixture of two B @ A matrices."""
    if a.shape != donor_a.shape or b.shape != donor_b.shape or b.shape[1] != a.shape[0]:
        raise ValueError("Incompatible LoRA shapes")
    recipient = b.clone() if hasattr(b, "clone") else b.copy()
    donor = donor_b * 0
    recipient[rows, :] = 0
    donor[rows, :] = donor_b[rows, :]
    return concatenate((a, donor_a), 0), concatenate((recipient, donor), 1)


@contextmanager
def partial_q(module, arm, group, config):
    import torch

    donor = SIBLING[arm]
    a, b = module.lora_A[arm], module.lora_B[arm]
    rank, alpha = module.r[arm], module.lora_alpha[arm]
    if b.weight.shape[0] != 2 * config.num_attention_heads * config.head_dim:
        raise ValueError("Unexpected query/gate layout")
    rows = packed_rows(config.num_attention_heads, config.head_dim, group)
    factors = splice_rows(a.weight, b.weight, module.lora_A[donor].weight,
                          module.lora_B[donor].weight, rows, torch.cat)
    try:
        for container, weight in zip((module.lora_A, module.lora_B), factors):
            out_size, in_size = weight.shape
            linear = torch.nn.Linear(in_size, out_size, bias=False,
                                     dtype=weight.dtype, device=weight.device)
            linear.requires_grad_(False).weight.copy_(weight)
            container[arm] = linear.eval()
        module.r[arm] = 2 * rank
        module.lora_alpha[arm] = 2 * alpha
        yield
    finally:
        module.lora_A[arm], module.lora_B[arm] = a, b
        module.r[arm], module.lora_alpha[arm] = rank, alpha


def matched_scales(projections):
    """Use exact small Gram matrices to compute ||s B A||_F without materializing BA."""
    norms = {}
    for arm in SIBLING:
        squared = 0.0
        for module in projections.values():
            a = module.lora_A[arm].weight.detach().double()
            b = module.lora_B[arm].weight.detach().double()
            squared += float(((a @ a.T) * (b.T @ b)).sum()) * module.scaling[arm] ** 2
        if squared <= 0 or not isfinite(squared):
            raise ValueError("Degenerate adapter norm")
        norms[arm] = sqrt(squared)
    return {arm: min(norms.values()) / norm for arm, norm in norms.items()}


@contextmanager
def route(model, projections, arm, layers=(), components=(), scale=1.0):
    """Use each adapter's own A and B factors. Restore all settings on exit."""
    if not isfinite(scale) or scale < 0 or (arm == "base" and scale != 1):
        raise ValueError("Invalid adapter scale")
    sources, partial = assignment(arm, layers, components)
    with ExitStack() as stack:
        stack.callback(model.requires_grad_, False)
        for key, module in projections.items():
            source = sources[key]
            stack.callback(module.enable_adapters, not module.disable_adapters)
            stack.callback(module.set_adapter, list(module.active_adapters))
            if source != "base":
                module.set_adapter(source)
                stack.callback(module.scaling.__setitem__, source, module.scaling[source])
                module.scaling[source] *= scale
            module.enable_adapters(source != "base")
        if partial:
            stack.enter_context(partial_q(projections[15, "q_proj"], arm, partial,
                                          model.config.text_config))
        model.requires_grad_(False).eval()
        yield
