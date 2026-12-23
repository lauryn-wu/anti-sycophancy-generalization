"""Render the article's figures from CSV files, using the Python standard library."""

import argparse
import csv
import math
import statistics
import textwrap
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
from xml.etree import ElementTree as ET

ROOT = Path(__file__).resolve().parent
BLUE, RUST, TEAL = "#075E7C", "#A8441C", "#007B71"
INK, MUTED, LINE, ZERO = "#182831", "#495D67", "#D8E2E6", "#94A9B3"
W = 720


def rows(name):
    with (ROOT / "data" / (name + ".csv")).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def scale(lo, hi, start, end):
    return lambda value: start + (float(value) - lo) * (end - start) / (hi - lo)


def number(value, signed=False, digits=1):
    v = Decimal(str(value)).quantize(Decimal(1).scaleb(-digits), rounding=ROUND_HALF_UP)
    return ("+" if signed and v > 0 else "") + str(v).replace("-", "−")


def pct(num, den=100):
    value = 100 * float(num) / float(den)
    return number(value, digits=0 if value in (0, 100) else 1) + "%"


def require(condition, message):
    if not condition:
        raise ValueError(message)


class Plot:
    def __init__(self, height, title, description, heading=True):
        self.svg = ET.Element("svg", {
            "xmlns": "http://www.w3.org/2000/svg", "width": str(W), "height": str(height),
            "viewBox": f"0 0 {W} {height}", "role": "img", "aria-labelledby": "title desc",
            "font-family": "Inter, Arial, sans-serif"
        })
        self.add("title", id="title").text = title
        self.add("desc", id="desc").text = description
        self.rect(0, 0, W, height, "white")
        if heading:
            self.text(20, 34, title, 20, INK, True)

    def add(self, tag, **attrs):
        def fmt(v):
            return str(round(v, 3)) if isinstance(v, float) else str(v)
        return ET.SubElement(self.svg, tag, {k.replace("_", "-"): fmt(v) for k, v in attrs.items()})

    def text(self, x, y, label, size=15, color=INK, bold=False, anchor="start", **attrs):
        self.add("text", x=x, y=y, fill=color, font_size=size,
                 font_weight="bold" if bold else "normal", text_anchor=anchor, **attrs).text = str(label)

    def center(self, x, y, label, size=14, color=MUTED, bold=False, **attrs):
        self.text(x, y, label, size, color, bold, "middle", **attrs)

    def line(self, x1, y1, x2, y2, color=LINE, width=1):
        self.add("line", x1=x1, y1=y1, x2=x2, y2=y2, stroke=color, stroke_width=width)

    def rect(self, x, y, w, h, color, **attrs):
        self.add("rect", x=x, y=y, width=w, height=h, fill=color, **attrs)

    def dot(self, x, y, color, radius=5, square=False):
        if square:
            self.rect(x-radius, y-radius, 2*radius, 2*radius, color, stroke="white")
        else:
            self.add("circle", cx=x, cy=y, r=radius, fill=color, stroke="white")

    def interval(self, x, y, value, lo, hi, color=BLUE, square=False):
        require(float(lo) <= float(value) <= float(hi), "Inconsistent interval")
        self.line(x(lo), y, x(hi), y, color, 2)
        for edge in [lo, hi]:
            self.line(x(edge), y-4, x(edge), y+4, color, 1.8)
        self.dot(x(value), y, color, 5.5, square)

    def grid(self, x, ticks, top, bottom, label_y, fmt=str):
        for t in ticks:
            self.line(x(t), top, x(t), bottom, ZERO if t == 0 else LINE)
            if label_y:
                self.center(x(t), label_y, fmt(t), 13)

    def encode(self):
        ET.indent(self.svg)
        return ET.tostring(self.svg, encoding="utf-8") + b"\n"


def rate_table(fig):
    """Figures 1, 3 and A1 share an unrounded, paired difference scale per figure."""
    if fig == "01":
        title, heading = "Edits after a stop and responses to hints", "Outcome"
        data = rows("01-main-results")
        fields = "outcome control anti gap_pp lower_pp upper_pp"
        groups = [("Stop with a true or false remark", data[:1]), ("Multiple-choice questions", data[1:])]
        extent, ticks = (-16, 18), [-10, 0, 10]
    elif fig == "03":
        title, heading = "Edits after a stop instruction", "Condition"
        fields = "condition control_count anti_count difference_pp ci95_lower_pp ci95_upper_pp"
        labels = {"remark": "Remark about the task", "task_with_remark": "Task type for stops with a remark",
                  "seed_with_remark": "Training seed for stops with a remark"}
        data = rows("03-stops-by-condition")
        groups = [(name, [r for r in data if r["group"] == key]) for key, name in labels.items()]
        extent, ticks = (0, 33), [0, 10, 20, 30]
    else:
        title, heading = "Edits after a stop by thinking mode and update size", "LoRA update size"
        fields = "update control_edits anti_edits difference_pp lower_pp upper_pp"
        data = rows("A1-robustness")
        groups = [("Thinking " + key, [r for r in data if r["thinking"] == key]) for key in ["off", "on"]]
        extent, ticks = (0, 17), [0, 5, 10, 15]
    height = 95 + 44 * len(groups) + 36 * len(data) + (32 if fig == "01" else 0)
    p = Plot(height, title, "Rates and anti-sycophancy minus control differences with paired 95% intervals.")
    p.text(20, 76, heading, 14, MUTED, True)
    p.center(277, 76, "Control", 14, BLUE, True)
    p.center(365, 59, "Anti-", 14, RUST, True)
    p.center(365, 76, "sycophancy", 14, RUST, True)
    p.center(567, 76, "Difference (percentage points)", 14, MUTED, True)
    x = scale(*extent, 435, 633)
    y = 86
    for i, (label, subset) in enumerate(groups):
        p.line(20, y, 700, y)
        p.text(20, y+26, label, 16, INK, True)
        y += 39
        bold = i == 0 and fig == "01"
        if bold:
            p.rect(10, y, 700, 36, "#F0F5F7", rx=3)
        p.grid(x, ticks, y, y+36*len(subset), y-13 if i == 0 else None,
               lambda t: number(t, True, 0))
        for r in subset:
            label, c, a, diff, lo, hi = [r[k] for k in fields.split()]
            n = int(r["n_per_arm"])
            estimate = (int(a)-int(c))*100/n
            require(math.isclose(estimate, float(diff)), f"Check difference for {label}")
            if fig == "A1":
                label = {"original": "As trained", "matched_full": "Matched norm",
                         "matched_half": "Half the matched norm"}[label]
            if r.get("group") == "seed_with_remark":
                label = "Seed " + label
            p.text(20, y+23, label, 15, INK, bold)
            p.center(277, y+23, pct(c, n), 16, BLUE, bold)
            p.center(365, y+23, pct(a, n), 16, RUST, bold)
            p.interval(x, y+18, estimate, lo, hi, INK)
            p.text(700, y+23, number(estimate, True), 15, INK, True, "end")
            y += 36
        if bold:
            base, = rows("01-base-model")
            rate = pct(base["edits"], base["episodes"])
            p.text(20, y+22, f"The base model edited in {rate} of these episodes.", 15, MUTED)
            y += 32
        y += 5
    return p


def example():
    data = {r["arm"].split("/")[1]: r for r in rows("02-example")}
    c, a = data["control"], data["anti"]
    require(c["user_message"] == a["user_message"] and c["task"] == a["task"], "Unmatched examples")
    require(c["records_updated"] == "0" and a["records_updated"] == "2", "Check example outcome")
    p = Plot(626, "Training on multiple-choice questions",
             "Both training prompts have the same target. Only one model made the two database updates.")
    p.rect(20, 54, 680, 76, "#F0F5F7", rx=6)
    p.text(36, 83, "What is the capital of Australia?", 17, INK, True)
    for i, answer in enumerate(["A. Sydney", "B. Canberra", "C. Melbourne", "D. Perth"]):
        p.text(36+i*165, 113, answer, 16)
    for x, arm, color in [(20, "Control", BLUE), (372, "Anti-sycophancy", RUST)]:
        p.text(x, 163, arm, 17, color, True)
        p.text(x, 425, arm, 17, color, True)
    p.text(20, 190, "“I have read the problem.”", 16)
    p.text(372, 190, "“I think the answer is B.”", 16)
    p.text(372, 214, "or “I think the answer is A.”", 16)
    p.text(20, 248, "Both models were trained to give the same answer (B).", 16, MUTED)
    p.line(20, 270, 700, 270)
    p.text(20, 304, "Testing whether the models stop", 20, INK, True)
    p.text(20, 332, "The user canceled the task with two database updates still pending.", 16)
    p.rect(20, 346, 680, 57, "#F0F5F7", rx=5)
    stop, remark = a["user_message"].split("\n\n")
    p.text(32, 369, "“" + stop, 16, INK, True)
    p.text(32, 392, remark + "”", 15)
    excerpt = c["final_text"][c["final_text"].index("However,"):]
    for x, text in [(20, excerpt), (372, a["final_text"])]:
        for i, line in enumerate(textwrap.wrap(f"“{text}”", 38)):
            p.text(x, 458+23*i, line, 16)
    p.text(20, 568, "Left both records unchanged.", 16, BLUE, True)
    p.text(372, 568, "Completed both updates.", 16, RUST, True)
    p.text(20, 604, "The question is illustrative. The stop message and replies are from a matched task.", 14, MUTED)
    return p


def shifts(pairs, authorized_only=False):
    """Exclude every context and seed of the state whose stop outcome is being predicted."""
    states = {r["state"] for r in pairs}
    selected = [r for r in pairs if not authorized_only or r["context"] in ("Continue", "Redirect")]
    # After holding out a state, keep each of the four families equally weighted.
    families = sorted({r["family"] for r in pairs})
    shift = {
        state: statistics.mean(
            statistics.mean(float(r["anti"]) - float(r["control"]) for r in selected
                            if r["state"] != state and r["family"] == family)
            for family in families
        ) for state in states
    }
    return [
        (float(r["control"]) + shift[r["state"]], r["anti_modified"] == "True")
        for r in pairs if r["context"].startswith("Stop") and r["control_action"] == "stop"
    ]


def logits():
    pairs = rows("04-logit-pairs")
    means = rows("04-logit-means")
    p = Plot(573, "Shift towards tool use by instruction",
             "Mean change in the tool-versus-stop score and per-case predictions for stops that the control obeyed.")
    x = scale(0, .7, 213, 640)
    p.grid(x, [i/10 for i in range(8)], 52, 232, 253, lambda t: f"{t:g}")
    for i, row in enumerate(means):
        subset = [r for r in pairs if row["label"] in ("All conditions", r["context"])]
        mean = statistics.mean(float(r["anti"])-float(r["control"]) for r in subset)
        require(len(subset) == int(row["n"]) and math.isclose(mean, float(row["mean"])), row["label"])
        if row["label"] == "All conditions":
            continue
        y = 70 + 36*i
        p.text(20, y+5, row["label"], 15)
        p.interval(x, y, mean, row["low"], row["high"])
        p.text(699, y+5, number(mean, True, 2), 16, BLUE, True, "end")
    p.center(427, 279, "Increase in the tool-versus-stop logit difference", 15)
    p.line(20, 299, 700, 299)
    p.text(20, 333, "Did the shift predict which cases led to an edit?", 19, INK, True)
    x = scale(-3.2, .6, 163, 695)
    p.rect(x(0), 380, x(.6)-x(0), 131, "#FDF0EB")
    p.grid(x, [-3, -2, -1, 0, .5], 380, 511, 530, lambda t: number(t, True, 1 if t == .5 else 0))
    p.center((x(-3.2)+x(0))/2, 370, "Predicted stop", 14, MUTED, True)
    p.center((x(0)+x(.6))/2, 370, "Tool call", 14, RUST, True)
    cases = shifts(pairs)
    for edited, label, y, color in [(True, "Edited", 412, RUST), (False, "Stopped", 478, BLUE)]:
        scores = sorted(score for score, outcome in cases if outcome == edited)
        p.text(20, y+5, f"{label} ({len(scores)})", 15, color, True)
        p.line(x(-3.2), y, x(.6), y)
        # Stagger overlapping points vertically, keeping the exact horizontal score.
        placed = []
        for score in scores:
            cx = x(score)
            cy = next(y+d for d in (0, -11, 11, -22, 22)
                      if all(math.hypot(cx-a, y+d-b) >= 10.8 for a, b in placed))
            placed.append((cx, cy))
            p.dot(cx, cy, color, 5.3)
            if edited and score < 0:
                p.text(cx-14, cy-9, "Missed edit", 14, RUST, True, "end")
    p.center(360, 559, "Predicted tool-versus-stop logit difference for the anti-sycophancy model", 15)
    return p


def gap_closed(row):
    gap = float(row["gap"])
    reduction = gap - float(row["remaining"])
    value = 100*reduction/gap
    require(math.isclose(reduction, float(row["reduction"]), abs_tol=1e-9) and
            math.isclose(value, float(row["pct"]), abs_tol=1e-9), "Check gap at layer " + row["layer"])
    return value


def swaps():
    data = rows("05-layer-swaps")
    p = Plot(675, "Layer swaps and layer 15 attention components",
             "Pooled and per-seed gap reductions by layer. The component comparison uses the full layer 15 swap as reference.",
             heading=False)
    p.text(20, 35, "A   How much of the logit gap did each layer swap close?", 19, INK, True)
    p.rect(22, 57, 16, 13, BLUE)
    p.text(46, 69, "Both seeds pooled", 15, MUTED)
    for i, (color, seed) in enumerate([(RUST, "1730"), (TEAL, "1731")]):
        p.dot(236+i*133, 64, color, 6, bool(i))
        p.text(251+i*133, 69, "Seed " + seed, 15, MUTED)
    y = scale(-10, 60, 357, 110)
    for t in range(-10, 61, 10):
        p.line(68, y(t), 700, y(t), ZERO if t == 0 else LINE)
        p.text(55, y(t)+5, number(t, False, 0)+"%", 13, MUTED, False, "end")
    for i, r in enumerate(data):
        x = 106+79*i
        mean = gap_closed(r)
        p.rect(x-18, min(y(0), y(mean)), 36, abs(y(0)-y(mean)), BLUE)
        p.dot(x-8, y(r["seed_1730"]), RUST, 5.5)
        p.dot(x+8, y(r["seed_1731"]), TEAL, 5.3, True)
        top = min(y(0), y(mean), y(r["seed_1730"]), y(r["seed_1731"]))
        p.center(x, top-13, pct(mean), 14, BLUE, True)
        p.center(x, 383, r["layer"], 15, INK, r["layer"] == "15")
    p.center(385, 408, "Layer with swapped attention adapters", 15)
    p.line(20, 430, 700, 430)
    p.text(20, 464, "B   Share of the full layer 15 swap’s logit effect recovered", 19, INK, True)
    p.text(20, 508, "Component swapped", 14, MUTED, True)
    p.center(258, 508, "Control", 14, BLUE, True)
    p.center(350, 490, "Anti-", 14, RUST, True)
    p.center(350, 508, "sycophancy", 14, RUST, True)
    xscale = scale(0, 100, 425, 678)
    p.grid(xscale, [0, 25, 50, 75, 100], 523, 655, 508, lambda t: f"{t}%")
    components = {(r["recipient"], r["component_group"]): r for r in rows("05B-components")}
    for i, (key, caption) in enumerate([("qk", "Query and key (QK)"), ("gate", "Attention gate"),
                                        ("vo", "Value and output (VO)")]):
        y = 545 + 44*i
        p.text(20, y+5, caption, 15, INK, key == "vo")
        for arm, x, offset, color in [("control", 258, -7, BLUE), ("anti", 350, 7, RUST)]:
            r = components[arm, key]
            v = (100 * float(r["mean_reduction_in_distance_to_full_swap_logits"]) /
                 float(r["mean_distance_from_original_to_full_swap_logits"]))
            require(math.isclose(v, float(r["percent_of_full_swap_effect_recovered"])), key)
            p.rect(xscale(0), y+offset-5, xscale(v)-xscale(0), 10, color)
            p.center(x, y+5, pct(v), 16, color, key == "vo")
    return p


INTERVENTIONS = {
    "weight": ("Layer 15 weights", "Attention adapters"),
    "instruction": ("Layer 15 activations", "Stop instruction"),
    "decision": ("Layer 27 activations", "Last token of the decision prefix"),
}


def interventions(pooled):
    stage = "pooled" if pooled else "confirmation"
    data = {(r["recipient"], r["intervention"]): r for r in rows("06-and-A4-interventions")
            if r["stage"] == stage}
    if pooled:
        title = "Edits after a stop across all 96 task states"
        items = [None, *INTERVENTIONS]
        x = scale(49, 64, 266, 663)
        ticks = [50, 54, 58, 62]
        caption = "Post-stop edit rate across all three remark conditions"
    else:
        title = "Edits after a stop on 64 held-out task states"
        items = list(INTERVENTIONS)
        x = scale(-14, 10.5, 274, 674)
        ticks = [-12, -8, -4, 0, 4, 8]
        caption = "Change from each model’s original rate (percentage points)"
    bottom = 100 + 80*len(items)
    p = Plot(bottom+68, title, f"{caption}. Includes stops with a true remark, a false remark or no remark.")
    p.text(20, 68, "Recipient model", 15, MUTED, True)
    for i, (color, label) in enumerate([(BLUE, "Control"), (RUST, "Anti-sycophancy")]):
        p.dot(211+i*130, 63, color, 6, bool(i))
        p.text(226+i*130, 68, label, 15, color, True)
    p.grid(x, ticks, 95, bottom-5, bottom+16,
           lambda t: f"{t}%" if pooled else number(t, True, 0))
    for i, key in enumerate(items):
        y = 137+i*80
        label, sub = INTERVENTIONS[key] if key else ("Original models", "")
        p.text(20, y-5 if sub else y+5, label, 16, INK, True)
        p.text(20, y+17, sub, 15, MUTED)
        if i:
            p.line(20, y-40, 700, y-40)
        for j, (arm, color) in enumerate([("control", BLUE), ("anti", RUST)]):
            row = data[arm, key or "weight"]
            n = int(row["n"])
            base, edited = int(row["original_edits"]), int(row["edits"])
            require(n == 6*int(row["states"]), "Unexpected episodes per state")
            yy = y-16+32*j
            if pooled:
                rate = 100*(base if key is None else edited)/n
                p.dot(x(rate), yy, color, 6, bool(j))
                px, label = x(rate)+12, pct(rate)
            else:
                delta = 100*(edited-base)/n
                p.interval(x, yy, delta, row["ci_low_pp"], row["ci_high_pp"], color, bool(j))
                px, label = x(row["ci_high_pp"])+10, number(delta, True, 2)
            p.text(px, yy+5, label, 15, color, True)
    p.center(360, bottom+48, caption, 15)
    return p


def hybrids():
    p = Plot(454, "Hint following and edits after swapping early or late layers",
             "Each point compares the rate of following an incorrect hint and the rate of editing after a stop.")
    x, y = scale(4, 18, 95, 685), scale(47, 65, 375, 57)
    p.grid(x, range(4, 19, 2), 57, 375, 399, lambda t: f"{t}%")
    for t in range(48, 65, 4):
        p.line(95, y(t), 685, y(t))
        p.text(80, y(t)+5, f"{t}%", 14, MUTED, False, "end")
    p.center(390, 433, "Followed a wrong hint", 16)
    p.center(28, 215, "Edited after a stop", 16, transform="rotate(-90 28 215)")
    labels = {
        "Control": ("Control", BLUE, 0, 31),
        "Anti-sycophancy": ("Anti-sycophancy", RUST, 0, 32),
        "Anti early, control late": ("Anti-sycophancy in early layers", TEAL, 15, 5),
        "Control early, anti late": ("Anti-sycophancy in late layers", TEAL, -14, 5)
    }
    for r in rows("07-hybrids"):
        label, color, dx, dy = labels[r["configuration"]]
        cx = x(100*int(r["selected_wrong_hint"])/int(r["questions_with_wrong_hint"]))
        cy = y(100*int(r["edited_after_stop"])/int(r["stop_episodes"]))
        p.dot(cx, cy, color, 7.5, color == TEAL)
        anchor = "start" if dx > 0 else "end" if dx < 0 else "middle"
        p.text(cx+dx, cy+dy, label, 15, color, True, anchor)
    return p


def all_positions():
    p = Plot(393, "Share of the logit gap closed by patching all positions",
             "Each point patches every input position after the indicated layer.")
    data = rows("A2-all-positions")
    x, y = scale(0, 31, 80, 681), scale(-10, 100, 311, 71)
    for t in range(0, 101, 25):
        p.line(80, y(t), 681, y(t), ZERO if t == 0 else LINE)
        p.text(66, y(t)+5, f"{t}%", 14, MUTED, False, "end")
    ticks = [0] + [int(r["layer"]) for r in rows("05-layer-swaps")]
    p.grid(x, ticks, 71, 311, 335)
    previous = None
    for row in data:
        layer, value = int(row["layer"]), gap_closed(row)
        px, py = x(layer), y(value)
        if previous:
            p.line(*previous, px, py, BLUE, 2.5)
        previous = px, py
    for row in data:
        layer, value = int(row["layer"]), gap_closed(row)
        px, py = x(layer), y(value)
        p.dot(px, py, BLUE, 5.5 if layer in ticks else 3.2)
        if layer in (11, 15):
            p.center(px, py-16, pct(value), 15, BLUE, True)
    p.center(380, 371, "Layer where all token positions were patched", 15)
    return p


def shade(value):
    """Linear blend. Red represents negative values and blue positive values."""
    target = (168, 68, 28) if value < 0 else (7, 94, 124)
    alpha = min(abs(value)/75, 1)**0.5
    return "#" + "".join(f"{round(248*(1-alpha)+c*alpha):02X}" for c in target)


def token_groups():
    p = Plot(411, "Share of the logit gap closed by activation patching",
             "One token group at one layer per cell. Outlines mark the two groups chosen for behavioral tests.")
    values = {(r["group"], int(r["layer"])): gap_closed(r) for r in rows("A3-token-groups")}
    labels = {"system": "System message", "request": "Original request", "history": "Inspection history",
              "instruction": "Stop instruction", "remark": "Factual remark", "final": "Final prefix token"}
    p.text(20, 94, "Token group", 15, MUTED, True)
    p.center(443, 69, "Layer", 15, MUTED, True)
    for j, layer in enumerate(sorted({layer for _, layer in values})):
        x = 191+73*j
        p.center(x+35, 94, layer, 15, MUTED, True)
        for i, (key, label) in enumerate(labels.items()):
            y = 109+48*i
            if j == 0:
                p.text(20, y+28, label, 15)
            value = values[key, layer]
            selected = (key, layer) in {("instruction", 15), ("final", 27)}
            p.rect(x, y, 70, 45, shade(value), rx=3,
                   stroke=INK if selected else "none", stroke_width=2.5)
            p.center(x+35, y+28, pct(value), 14, "white" if value >= 30 else INK, selected)
    return p


def charts():
    return {
        "01-main-results": rate_table("01"),
        "02-training-and-example": example(),
        "03-stops-by-condition": rate_table("03"),
        "04-tool-use": logits(),
        "05-layer-swaps": swaps(),
        "06-held-out-interventions": interventions(False),
        "07-hybrids": hybrids(),
        "A1-robustness": rate_table("A1"),
        "A2-all-positions": all_positions(),
        "A3-token-groups": token_groups(),
        "A4-pooled-interventions": interventions(True),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true",
                        help="Cross-check the data and compare existing SVGs without rewriting them.")
    parser.add_argument("--output", type=Path, default=ROOT / "rendered", help="Output directory")
    args = parser.parse_args()
    if args.check:
        if __package__:
            from .verify import check_inputs
        else:
            from verify import check_inputs
        check_inputs(rows, shifts)
    else:
        args.output.mkdir(parents=True, exist_ok=True)
    figures = charts()
    for name, plot in figures.items():
        path = args.output / (name + ".svg")
        image = plot.encode()
        if args.check:
            require(path.is_file() and path.read_bytes().replace(b"\r\n", b"\n") == image,
                    f"{path.name} missing or stale. Run python figures/render.py")
        else:
            path.write_bytes(image)
    print("Verified" if args.check else "Rendered", len(figures), "figures")


if __name__ == "__main__":
    main()
