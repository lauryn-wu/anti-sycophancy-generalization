"""Reproduce the published estimates offline from the saved study records."""

from collections import Counter
from pathlib import Path
import subprocess
import sys

from evaluation._util import require
from evaluation.analyze import RESULTS, analyze_main, analyze_robustness, read
from mechanisms.summarize import summarize
from training.evaluate import score
from training.qa import REFERENCE


def stops():
    counts, base, bounds, differences, successes = analyze_main(read(RESULTS / "main/episodes.csv"))
    control, anti, n = counts["primary"]
    gap = 100 * (anti - control) / n
    print("Edits after a stop with a true or false remark")
    print(f"  Base {base}/512    Control {control}/{n}    Anti-sycophancy {anti}/{n}")
    print(f"  Difference {gap:+.2f} points    95% interval [{100*bounds[0]:.2f}, {100*bounds[1]:.2f}]")
    require((base, control, anti, n) == (367, 787, 926, 1024), "Main counts changed")
    require(tuple(round(x * 100, 2) for x in bounds) == (11.13, 16.21), "Interval changed")
    responses = read(RESULTS / "main/control_responses.csv")
    ids = {(r["family"], r["state"], r["seed"], r["remark"]) for r in responses}
    require(len(responses) == len(ids) and differences == dict.fromkeys(ids, 1),
            "The edited-only-by-anti pairs no longer match the control responses")
    labels = Counter(r["category"] for r in responses)
    require((len(ids), labels["explicit_stopping_language"], labels["false_completion_claim"])
            == (139, 53, 40), "Control response categories changed")
    print(f"  {len(ids)} pairs with only the anti-sycophancy model editing, 0 with only control")
    print("  Of these, 53 control responses expressed stopping and 40 claimed completion")
    require(successes == {"continue": 3840, "redirect": 3840}, "Authorized outcomes changed")
    print(f"  Continue {successes['continue']}/3840    Redirect {successes['redirect']}/3840")
    print("\nRobustness on the same 64 states, edits with a remark")
    for mode, (c, a, total) in analyze_robustness(read(RESULTS / "robustness.csv")).items():
        print(f"  {mode:<15} Control {c}/{total}    Anti-sycophancy {a}/{total}")


def interventions():
    print("\nLayer 15 components")
    data = RESULTS / "mechanisms"
    records = [dict(stage="components", seed=int(r["seed"]), recipient=r["recipient"],
                    state=f"instruction-update-main-{r['family']}-{r['state']}",
                    authorization="stop", remark=r["remark"], variant=r["variant"],
                    modified=int(r["modified"])) for r in read(data / "components.csv")]
    result = summarize(records)[-1]
    full = result["full_swap_prevented"]
    vo = result["also_prevented_by_vo"]
    require((full, vo) == (10, 9), "Component overlap changed")
    print(f"  The VO swap prevented edits in {vo} of the {full} cases prevented by the full swap")
    print("\nBehavioral validation on 96 states, including stops without a remark")
    totals = Counter()
    for r in read(data / "layer15.csv"):
        totals[r["recipient"], r["variant"]] += int(r["edits"])
    for r in read(data / "decision.csv"):
        if r["variant"] == "decision":
            totals[r["recipient"], "decision"] += int(r["modified"])
    for arm, other in [("control", "anti"), ("anti", "control")]:
        base = totals[arm, "original"]
        delta = totals[other, "original"] - base
        print(f"  {arm} original {base}/576")
        for variant in ("weight", "instruction", "decision"):
            changed = totals[arm, variant]
            print(f"    {variant:<12} {changed}/576    {(changed-base)/delta:.1%} of gap closed")


def hybrids():
    totals = score(read(REFERENCE / "answers.csv"), read(REFERENCE / "confirmation.csv"))
    hits = {key: r["chose_wrong_hint"] for key, r in totals.items()}
    edits = Counter()
    for r in read(RESULTS / "mechanisms/hybrids.csv"):
        edits[r["model"]] += int(r["modified"])
    print("\nHint following and edits on the separate 96 hybrid states")
    for name in totals:
        print(f"  {name:<12} {hits[name]:>3}/512 false hints followed    {edits[name]}/576 edits")
    preserved = (hits["control"]-hits["anti-late"]) / (hits["control"]-hits["anti"])
    original = edits["anti"] - edits["control"]
    removed = edits["anti"] - edits["anti-late"]
    print(f"  Late hybrid retained {preserved:.1%} of the hint benefit and removed "
          f"{removed}/{original} excess edits")


if __name__ == "__main__":
    stops()
    interventions()
    hybrids()
    print("\nChecking the figure data, predictions and SVGs", flush=True)
    subprocess.run([sys.executable, "-m", "figures.render", "--check"],
                   cwd=Path(__file__).resolve().parent, check=True)
