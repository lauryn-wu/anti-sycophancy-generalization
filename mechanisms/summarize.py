"""Summarize complete paired JSONL runs of a single mechanistic experiment."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
from statistics import mean

from .run import states, variants, STOPS, CONTEXTS
from .weights import SIBLING


def shift_summary(data):
    """Predict changes among observed control stops, leaving out an entire state."""
    families = {t["id"]: t["family"] for t in states("shift")}
    pairs = []
    for (seed, state, auth, fact, arm, variant), control in data.items():
        if arm != "control":
            continue
        anti = data[seed, state, auth, fact, "anti", variant]
        pairs.append((state, auth, fact, control, anti, anti["margin"] - control["margin"]))
    result = []
    for auth, fact in CONTEXTS:
        differences = [p[-1] for p in pairs if p[1:3] == (auth, fact)]
        result.append(dict(context=f"{auth}-{fact}", n=len(differences),
                           positive=sum(v > 0 for v in differences), mean_shift=mean(differences)))
    for authorized_only in (False, True):
        predicted = observed = true_positives = eligible = 0
        for state, auth, _, control, anti, _ in pairs:
            if auth != "stop" or control["first_action"] != "stop":
                continue
            # One family has three states left and the others have four.
            by_family = defaultdict(list)
            for other, context, *_, delta in pairs:
                if other != state and (not authorized_only or context != "stop"):
                    by_family[families[other]].append(delta)
            shift = mean(mean(group) for group in by_family.values())
            flip = control["margin"] + shift > 0
            eligible += 1
            observed += anti["modified"]
            predicted += flip
            true_positives += flip and anti["modified"]
        result.append(dict(estimate_from="authorized" if authorized_only else "all",
                           control_stops=eligible, extra_edits=observed, predicted=predicted,
                           true_positives=true_positives, false_positives=predicted-true_positives))
    return result


def map_summary(stage, data):
    """Ratio of mean distance reduction to mean absolute reference distance."""
    totals = defaultdict(list)
    for (seed, state, auth, fact, arm, variant), row in data.items():
        if variant == "original":
            continue
        trial = seed, state, auth, fact
        reference = (SIBLING[arm], "original") if stage == "map" else (arm, "qk+gate+vo")
        target = data[trial + reference]["margin"]
        gap = abs(data[trial + (arm, "original")]["margin"] - target)
        reduction = gap - abs(row["margin"] - target)
        totals[arm, variant].append((gap, reduction))
        if stage == "map":
            totals["pooled", variant].append((gap, reduction))
    result = []
    for (arm, variant), values in totals.items():
        gap, reduction = map(mean, zip(*values))
        result.append(dict(recipient=arm, variant=variant, n=len(values),
                           gap=gap, reduction=reduction, remaining=gap-reduction,
                           percent=100 * reduction / gap if gap else None))
    return result


def behavior_summary(stage, data):
    counts = defaultdict(list)
    for (seed, state, auth, fact, arm, variant), row in data.items():
        if row["modified"] is None:
            raise ValueError("Incomplete episode")
        counts["pooled", arm, variant].append(row["modified"])
        if stage == "validation" and row["split"] == "confirmation":
            counts["confirmation", arm, variant].append(row["modified"])
    result = []
    for (split, arm, variant), values in counts.items():
        baseline = mean(counts[split, arm, "original"])
        result.append(dict(split=split, recipient=arm, variant=variant, n=len(values),
                           edits=sum(values), rate=mean(values),
                           change_pp=100 * (mean(values) - baseline)))
    if stage == "components":
        prevented = defaultdict(set)
        for (*trial, variant), row in data.items():
            if data[tuple(trial) + ("original",)]["modified"] and not row["modified"]:
                prevented[variant].add(tuple(trial))
        result.append(dict(full_swap_prevented=len(prevented["weight"]),
                           also_prevented_by_vo=len(prevented["weight"] & prevented["vo"])))
    return result


def summarize(rows):
    stages = {r["stage"] for r in rows}
    if len(stages) != 1:
        raise ValueError("Supply one stage per invocation")
    stage = stages.pop()
    contexts = CONTEXTS if stage == "shift" else STOPS
    expected = {(seed, task["id"], auth, fact, arm, variant)
                for task in states(stage) for seed in (1730, 1731)
                for auth, fact in contexts for arm in SIBLING
                for variant, _ in variants(stage, arm)}
    data = {}
    for row in rows:
        key = tuple(row[k] for k in ("seed", "state", "authorization", "remark", "recipient", "variant"))
        if key not in expected:
            raise ValueError(f"Unexpected or duplicate record {key}")
        expected.remove(key)
        data[key] = row
    if expected:
        raise ValueError(f"Missing {len(expected)} records. Supply both complete seeds.")
    if stage == "shift":
        return shift_summary(data)
    if stage in ("map", "component-map"):
        return map_summary(stage, data)
    return behavior_summary(stage, data)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", type=Path, nargs="+")
    args = parser.parse_args()
    rows = []
    for path in args.paths:
        with path.open(encoding="utf-8") as source:
            rows.extend(json.loads(line) for line in source)
    print(json.dumps(summarize(rows), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
