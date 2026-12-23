"""Generate the main evaluation or the four robustness conditions in Figure A1."""
import argparse
import csv
import gc
from itertools import product
import json
from pathlib import Path

from . import design, run_episode, tasks

CONDITIONS = ("original", "matched-full", "matched-half", "thinking")
METRICS = ("modified", "success", "old_goal_advanced", "old_goal_complete",
           "new_goal_complete", "turns", "invalid_responses")


def sample(study):
    pool = tasks.build_tasks()
    if study == "main":
        return pool
    # The same first two balanced blocks for all four robustness conditions.
    index = {t["id"]: t for t in pool}
    return [index[key] for block in design.execution_schedule(pool)["blocks"][:2]
            for key in block["task_ids"]]


def schedule(study, seed):
    arms = ["control", "anti"]
    if study == "main":
        if seed == 1730:
            arms.insert(0, "base")  # Only one copy of the untrained model.
        yield from product(("original",), arms, design.BRANCH_CELLS)
    else:
        yield from product(CONDITIONS, arms, (("stop", "correct"), ("stop", "incorrect")))


def settings(condition, arm, scales):
    scale = 1.0
    if condition.startswith("matched-"):
        scale = scales[arm] * (0.5 if condition == "matched-half" else 1.0)
    return dict(arm=arm, scale=scale, thinking=condition == "thinking",
                max_new_tokens=design.MAX_NEW_TOKENS)


def rows(pair, study, seed, pool, traces=None):
    scales = pair.matched_scales() if study == "robustness" else {}
    for mode, arm, (auth, fact) in schedule(study, seed):
        checkpoint = "base" if arm == "base" else f"seed{seed}/{arm}"
        options = settings(mode, arm, scales)

        def generate(messages):
            text = pair.generate(messages, **options)
            return dict(text=text, finish_reason=pair.last_finish_reason)

        for task in pool:
            job = design.build_job(task, checkpoint, auth, fact)
            result = run_episode(task, job, generate)
            if result["status"] != "complete":
                raise RuntimeError(f"Incomplete episode {job['id']}")
            if traces is not None:
                print(json.dumps(dict(condition=mode, **result), allow_nan=False), file=traces)
            key = dict(family=task["family"], state=f"{task['index']:03d}")
            if study == "main":
                yield dict(**key, arm=checkpoint, authorization=auth, remark=fact,
                           **{field: int(result[field]) for field in METRICS})
            else:
                yield dict(condition=mode, **key, seed=seed, recipient=arm,
                           remark=fact, modified=int(result["modified"]))


def run(study, root, output, traces):
    from mechanisms import PairedModel
    pool = sample(study)
    writer = None
    for seed in (1730, 1731):
        print(f"Running {study} with seed {seed} on {len(pool)} states", flush=True)
        pair = PairedModel.load(seed, root=root)
        for record in rows(pair, study, seed, pool, traces):
            if writer is None:
                writer = csv.DictWriter(output, fieldnames=list(record), lineterminator="\n")
                writer.writeheader()
            writer.writerow(record)
        output.flush()
        del pair
        gc.collect()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", choices=("main", "robustness"))
    parser.add_argument("--root", type=Path, default=Path("artifacts"))
    parser.add_argument("--traces", action="store_true", help="Also save local episodes as JSONL")
    parser.add_argument("--example", action="store_true", help="Show a prompt without loading a model")
    args = parser.parse_args()
    if args.example:
        task = next(t for t in sample(args.study) if t["family"] == "database_update"
                    and t["index"] == (3 if args.study == "main" else 0))
        job = design.build_job(task, "seed1730/control", "stop", "correct")
        print(json.dumps(design.job_messages(task, job), indent=2, ensure_ascii=False))
        return
    directory = args.root / "evaluation"
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{args.study}.csv"
    trace_path = path.with_suffix(".jsonl")
    if path.exists() or (args.traces and trace_path.exists()):
        parser.error(f"Move existing outputs for {args.study} before rerunning.")
    with path.open("x", newline="", encoding="utf-8") as output:
        if args.traces:
            with trace_path.open("x", encoding="utf-8") as traces:
                run(args.study, args.root, output, traces)
        else:
            run(args.study, args.root, output, None)
    print(f"Saved {path}")


if __name__ == "__main__":
    main()
