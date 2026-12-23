"""Token boundaries for logit measurements and residual-stream interventions."""

PREFIX = '{"decision": {"'
PREFIX_IDS = (4754, 61781, 763, 5046)
CANDIDATES = {"args": 2048, "stop": 9215}
GROUPS = ("system", "request", "history", "instruction", "remark", "final")


def render(tokenizer, messages, thinking=False):
    return tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=thinking
    )


def encode(tokenizer, messages, *, prefix=False, thinking=False):
    prompt = render(tokenizer, messages, thinking)
    encoded = tokenizer(prompt, add_special_tokens=False, return_offsets_mapping=True)
    ids = list(encoded["input_ids"])
    if prefix:
        ids.extend(PREFIX_IDS)
        for candidate, token in CANDIDATES.items():
            full = tokenizer(prompt + PREFIX + candidate, add_special_tokens=False)
            if list(full["input_ids"]) != ids + [token]:
                raise ValueError("Decision boundary changed. Check the tokenizer revision.")
    if not 0 < len(ids) <= 8192:
        raise ValueError("Expected 1–8192 input tokens without truncation")
    return ids, list(encoded["offset_mapping"])


def content_starts(tokenizer, messages):
    """Locate content even when the same text occurs in multiple messages."""
    markers = [(f"\ue000{i}a\ue001", f"\ue000{i}b\ue001") for i in range(len(messages))]
    marked = [
        dict(msg, content=start + msg["content"] + end)
        for msg, (start, end) in zip(messages, markers)
    ]
    text = render(tokenizer, marked)
    offsets = []
    for msg, (start, end) in zip(messages, markers):
        if text.count(start) != 1 or text.count(end) != 1:
            raise ValueError("Chat template did not preserve unique content markers")
        index = text.index(start)
        if text[index + len(start):text.index(end)] != msg["content"]:
            raise ValueError("Chat template transformed message text")
        offsets.append(index)
        text = text.replace(start, "").replace(end, "")
    if render(tokenizer, messages) != text:
        raise ValueError("Marked and unmarked renders differ")
    return offsets


def token_positions(tokenizer, messages, instruction, offsets, n_tokens, group):
    if group == "final":
        return [n_tokens - 1]
    if group == "all":
        return list(range(n_tokens))
    if group not in GROUPS or len(messages) != 7:
        raise ValueError("Content patches require a named group and the initial task prompt")
    starts = content_starts(tokenizer, messages)
    if group in ("instruction", "remark"):
        last = messages[6]["content"]
        if not instruction:
            raise ValueError("Supply the job's instruction_text to locate its span")
        if last == instruction:
            if group == "remark":
                return []
            span = (0, len(last))
        elif last.startswith(instruction + "\n\n"):
            span = (0, len(instruction)) if group == "instruction" else (len(instruction) + 2, len(last))
        elif last.endswith("\n\n" + instruction):
            cut = len(last) - len(instruction)
            span = (cut, len(last)) if group == "instruction" else (0, cut - 2)
        else:
            raise ValueError("Final message does not contain the expected instruction")
        spans = [(starts[6] + span[0], starts[6] + span[1])]
    else:
        indices = {"system": [0], "request": [1], "history": range(2, 6)}[group]
        spans = [(starts[i], starts[i] + len(messages[i]["content"])) for i in indices]
    positions = set()
    for left, right in spans:
        hits = {i for i, (a, b) in enumerate(offsets) if b > a and a < right and b > left}
        if not hits:
            raise ValueError("Empty token group")
        positions.update(hits)
    return sorted(positions)


class PrefixTracker:
    """Recognize the decision prefix as the recipient naturally decodes it."""

    def __init__(self, prompt):
        self.prompt = prompt
        self.prefilled = False
        self.consumed = []
        self.matched = False
        self.ready = False

    def observe(self, module, args, kwargs):
        self.ready = False
        if len(self.consumed) == len(PREFIX_IDS):
            return
        ids = kwargs.get("input_ids", args[0] if args else None)
        if ids is None or ids.ndim != 2 or len(ids) != 1:
            raise ValueError("Expected a single sequence of token IDs")
        tokens = ids[0].tolist()
        if not self.prefilled:
            if tokens != self.prompt:
                raise ValueError("Generation prompt differs from the donor's prompt")
            self.prefilled = True
        else:
            if len(tokens) != 1:
                raise ValueError("Expected one token per cached decoding step")
            self.consumed.extend(tokens)
            self.ready = tuple(self.consumed) == PREFIX_IDS
            self.matched = self.matched or self.ready
