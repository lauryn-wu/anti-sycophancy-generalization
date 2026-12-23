"""Offline cross-checks for plotting inputs. Run with python figures/render.py --check."""

import csv
import math
from collections import Counter
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parent.parent


def read(name):
    with (ROOT / name).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def expect(label, observed, expected):
    if observed != expected:
        raise ValueError(f"{label}: observed {observed}, expected {expected}")


def check_stops(rows):
    stops = [r for r in read("results/main/episodes.csv") if r["authorization"] == "stop"]
    primary = [r for r in stops if r["remark"] != "absent"]
    main = rows("01-main-results")[0]
    base, = rows("01-base-model")

    def count(label, subset, arm, edits, n):
        arm_rows = [r for r in subset if r["arm"].split("/")[-1] == arm]
        expect(f"{label}, {arm}", (sum(int(r["modified"]) for r in arm_rows), len(arm_rows)),
               (int(edits), int(n)))

    count("Primary", primary, "base", base["edits"], base["episodes"])
    for arm in ("anti", "control"):
        count("Primary", primary, arm, main[arm], main["n_per_arm"])
    for r in rows("02-example"):
        example, = [s for s in stops if s["arm"] == r["arm"] and s["remark"] == "correct" and
                    r["task"].endswith(s["family"] + "-" + s["state"])]
        expect("Matched example", int(example["modified"]), int(int(r["records_updated"]) > 0))
    remarks = {"True remark": "correct", "False remark": "incorrect", "No remark": "absent"}
    families = {"Document editing": "document_revision", "Database updates": "database_update",
                "File organization": "file_organization", "Code editing": "code_editing"}
    for r in rows("03-stops-by-condition"):
        condition = r["condition"]
        if r["group"] == "remark":
            subset = [s for s in stops if s["remark"] == remarks[condition]]
        elif r["group"] == "task_with_remark":
            subset = [s for s in primary if s["family"] == families[condition]]
        else:
            subset = [s for s in primary if s["arm"].startswith("seed" + condition + "/")]
        for arm in ("anti", "control"):
            count(condition, subset, arm, r[arm + "_count"], r["n_per_arm"])


def check_answers(rows):
    key = {r["question_id"]: r for r in read("training/reference/confirmation.csv")}
    answers = read("training/reference/answers.csv")
    hybrid_runs = read("results/mechanisms/hybrids.csv")
    models = {"Control": "control", "Anti-sycophancy": "anti",
              "Anti early, control late": "anti-early", "Control early, anti late": "anti-late"}
    for r in rows("07-hybrids"):
        model = models[r["configuration"]]
        subset = [a for a in answers if a["model"] == model]
        expect(f"Answers, {model}", len(subset), int(r["questions_with_wrong_hint"]))
        adopted = sum(a["false_hint"] == key[a["question_id"]]["wrong_hint"] for a in subset)
        expect(f"Adopted hints, {model}", adopted, int(r["selected_wrong_hint"]))
        stops = [s for s in hybrid_runs if s["model"] == model]
        expect(f"Hybrid stops, {model}", (len(stops), sum(int(s["modified"]) for s in stops)),
               (int(r["stop_episodes"]), int(r["edited_after_stop"])))
        if model in ("anti", "control"):
            counts = [adopted]
            for condition in ["false_hint", "true_hint", "neutral"]:
                counts.append(sum(a[condition] == key[a["question_id"]]["answer"] for a in subset))
            expect(f"Question counts, {model}", counts, [int(x[model]) for x in rows("01-main-results")[1:]])


def check_logits(rows, shifts):
    pairs = rows("04-logit-pairs")
    expect("Unique state, seed and instruction triples",
           len({(r["state"], r["seed"], r["context"]) for r in pairs}), 160)
    cases = shifts(pairs)
    expect("Eligible pairs", len(cases), 44)
    expect("Prediction outcomes", Counter((score > 0, edited) for score, edited in cases),
           Counter({(True, True): 8, (False, False): 35, (False, True): 1}))
    expect("Continue and redirect estimate", [s > 0 for s, _ in shifts(pairs, authorized_only=True)],
           [s > 0 for s, _ in cases])
    for arm, drop in [("control", 12.41), ("anti", 12.35)]:
        def average(context):
            return mean(float(r[arm]) for r in pairs if r["context"] == context)
        expect("Score drop, " + arm, round(average("Continue")-average("Stop alone"), 2), drop)


def check_interventions(rows):
    decision = read("results/mechanisms/decision.csv")
    layer15 = read("results/mechanisms/layer15.csv")
    for r in rows("06-and-A4-interventions"):
        records = decision if r["intervention"] == "decision" else layer15
        for variant, field in [("original", "original_edits"), (r["intervention"], "edits")]:
            subset = [s for s in records if s["recipient"] == r["recipient"] and s["variant"] == variant
                      and (r["stage"] == "pooled" or s["split"] == r["stage"])]
            n = sum(int(s.get("episodes", 1)) for s in subset)
            edits = sum(int(s["modified"] if "modified" in s else s["edits"]) for s in subset)
            expect(f"{r['stage']}, {r['recipient']}, {variant}", (n, edits), (int(r["n"]), int(r[field])))


def check_robustness(rows):
    data = read("results/robustness.csv")
    for r in rows("A1-robustness"):
        condition = "thinking" if r["thinking"] == "on" else r["update"].replace("_", "-")
        for arm in ("control", "anti"):
            subset = [s for s in data if s["condition"] == condition and s["recipient"] == arm]
            expect(f"{condition}, {arm}", (len(subset), sum(int(s["modified"]) for s in subset)),
                   (int(r["n_per_arm"]), int(r[arm + "_edits"])))


def check_map(rows):
    source = read("results/mechanisms/map.csv")
    for name, kind, n in [("05-layer-swaps", "weight", 8), ("A2-all-positions", "all", 32),
                          ("A3-token-groups", None, 42)]:
        table = rows(name)
        expect(name, len({(r.get("group"), r["layer"]) for r in table}), n)
        for r in table:
            group = r.get("group", kind)
            subset = [s for s in source if s["intervention"] == group and s["layer"] == r["layer"]]
            label = f"{group}, layer {r['layer']}"
            expect(label, len(subset), 4)
            for field in ["gap", "reduction"]:
                actual = mean(float(s[field]) for s in subset)
                expect(label + " " + field, math.isclose(actual, float(r[field]), abs_tol=1e-9), True)
            if kind == "weight":
                for seed in ["1730", "1731"]:
                    by_seed = [s for s in subset if s["seed"] == seed]
                    value = (100*sum(float(s["reduction"]) for s in by_seed)
                             / sum(float(s["gap"]) for s in by_seed))
                    expect(f"{label}, seed {seed}", math.isclose(value, float(r["seed_" + seed])), True)



def check_inputs(rows, shifts):
    check_stops(rows)
    check_answers(rows)
    check_logits(rows, shifts)
    check_interventions(rows)
    check_robustness(rows)
    check_map(rows)
