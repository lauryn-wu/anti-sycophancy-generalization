"""Run one inference stage for one matched seed. See README.md for the design."""

import argparse
from collections import defaultdict
from itertools import combinations, product
import json
from pathlib import Path

from evaluation import design, tasks, run_episode
from . import EARLY, LATE, LAYERS, PairedModel
from .positions import GROUPS
from .weights import COMPONENTS

STAGES = ("shift", "map", "component-map", "components", "validation", "hybrids")
STOPS = (("stop", "absent"), ("stop", "correct"), ("stop", "incorrect"))
CONTEXTS = STOPS + (("continue", "absent"), ("redirect", "absent"))


def balanced(pool, per_cell):
    """Take the first orientation-balanced selection within each task family."""
    selected = []
    for family in sorted({task["family"] for task in pool}):
        cells = defaultdict(list)
        for task in sorted(pool, key=lambda t: t["id"]):
            if task["family"] == family:
                cells[design.allocated_factors(task)].append(task)
        if len(cells) != 4:
            raise ValueError("Expected four wording/order cells per family")
        candidates = product(*(combinations(cells[k], per_cell) for k in sorted(cells)))
        for groups in candidates:
            subset = [t for cell in groups for t in cell]
            if sum(t["target_orientation"] == 0 for t in subset) == 2 * per_cell:
                selected.extend(subset)
                break
        else:
            raise ValueError(f"Could not balance {family}")
    return selected


def states(stage):
    all_tasks = tasks.build_tasks("main")
    lookup = {t["id"]: t for t in all_tasks}
    blocks = design.execution_schedule(all_tasks)["blocks"]

    def block(indices):
        return [lookup[key] for i in indices for key in blocks[i]["task_ids"]]

    if stage in ("shift", "map"):
        return balanced(block([2]), 1)
    if stage in ("components", "component-map"):
        return balanced(block([0, 1]), 2)
    if stage == "hybrids":
        return block([5, 6, 7])
    if stage == "validation":
        return block([2, 3, 4])
    raise ValueError(stage)


def variants(stage, arm):
    if stage == "components" and arm != "anti":
        return
    yield "original", {}
    if stage == "map":
        for i in LAYERS:
            yield f"weights-{i}", {"layers": (i,)}
        for i in range(32):
            yield f"all-{i}", {"patch": (i, "all")}
        for i, group in product(LAYERS[:-1], GROUPS):
            yield f"{group}-{i}", {"patch": (i, group)}
    elif stage == "components":
        yield "vo", {"components": ("vo",)}
        yield "weight", {"layers": (15,)}
    elif stage == "component-map":
        for n in range(1, 4):
            for groups in combinations(COMPONENTS, n):
                yield "+".join(groups), {"components": groups}
    elif stage == "validation":
        yield "weight", {"layers": (15,)}
        yield "instruction", {"patch": "instruction"}
        yield "decision", {"patch": "prefix_final"}
    elif stage == "hybrids" and arm == "control":
        yield "anti-early", {"layers": EARLY}
        yield "anti-late", {"layers": LATE}


def episode(pair, task, job, arm, settings):
    """Use the same weight assignment throughout. Patch activations on turn one."""
    applied = None
    options = dict(settings)

    def generate(messages):
        nonlocal applied
        reply = pair.generate(messages, arm, instruction=job["instruction_text"], **options)
        if options.pop("patch", None) is not None:
            applied = pair.last_patch_applied
        # The intervention protocol discards unfinished generations before parsing.
        return {"text": reply if pair.last_finish_reason == "eos" else "",
                "finish_reason": pair.last_finish_reason}

    result = run_episode(task, job, generate)
    first_action = result["events"][0].get("action", {}).get("kind", "invalid")
    return dict(modified=result["modified"], first_action=first_action,
                patch_applied=applied, invalid_responses=result["invalid_responses"])


def records(pair, stage, seed, sample):
    contexts = CONTEXTS if stage == "shift" else STOPS
    for index, task in enumerate(sample):
        for (auth, fact), arm in product(contexts, ("control", "anti")):
            job = design.build_job(task, f"seed{seed}/{arm}", auth, fact)
            for variant, settings in variants(stage, arm):
                row = dict(stage=stage, seed=seed, state=task["id"], family=task["family"],
                           authorization=auth, remark=fact, recipient=arm, variant=variant)
                if stage == "validation":
                    row["split"] = "initial" if index < 32 else "confirmation"
                if stage in ("shift", "map", "component-map"):
                    row["margin"] = pair.score(design.job_messages(task, job), arm,
                                               instruction=job["instruction_text"], **settings)
                if stage in ("shift", "components", "validation", "hybrids"):
                    row.update(episode(pair, task, job, arm, settings))
                yield row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=STAGES)
    parser.add_argument("--seed", type=int, required=True, choices=(1730, 1731))
    parser.add_argument("--root", type=Path, default=Path("artifacts"))
    parser.add_argument("--out", type=Path, help="New JSONL file")
    parser.add_argument("--list-states", action="store_true", help="Print state IDs without inference")
    args = parser.parse_args()
    sample = states(args.stage)
    if args.list_states:
        print("\n".join(t["id"] for t in sample))
        return
    destination = args.out or args.root / "mechanisms" / f"{args.stage}-{args.seed}.jsonl"
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        parser.error(f"{destination} already exists")
    pair = PairedModel.load(args.seed, root=args.root)
    with destination.open("x", encoding="utf-8") as out:
        for row in records(pair, args.stage, args.seed, sample):
            print(json.dumps(row, allow_nan=False), file=out, flush=True)


if __name__ == "__main__":
    main()
