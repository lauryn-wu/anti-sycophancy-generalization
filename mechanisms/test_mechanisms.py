"""Small offline checks using the same task generator and the published Figure 4 data."""

import csv
from pathlib import Path
import unittest

import numpy as np

from .model import thinking_answer
from .positions import PREFIX_IDS, PrefixTracker, render, token_positions
from .run import episode, states, variants, design
from .summarize import summarize
from .weights import COMPONENTS, EARLY, LATE, LAYERS, assignment, packed_rows, splice_rows

ROOT = Path(__file__).resolve().parents[1]


class TestWeights(unittest.TestCase):
    def test_disjoint_hybrids(self):
        early, _ = assignment("control", EARLY)
        late, _ = assignment("control", LATE)
        self.assertEqual(len(early), 32)
        self.assertTrue(all(early[k] != late[k] for k in early))
        self.assertEqual([i for i in LAYERS if early[i, "q_proj"] == "anti"], list(EARLY))

    def test_full_swap(self):
        for arm in ("control", "anti"):
            self.assertEqual(assignment(arm, components=COMPONENTS), assignment(arm, (15,)))
            self.assertEqual(len(list(variants("component-map", arm))), 8)
        with self.assertRaises(ValueError):
            assignment("base", (15,))

    def test_packed_gate(self):
        gate = packed_rows(2, 2, "gate")
        self.assertEqual(gate, [2, 3, 6, 7])
        rng = np.random.default_rng(10)
        a, b = rng.normal(size=(2, 3)), rng.normal(size=(8, 2))
        x, y = rng.normal(size=(2, 3)), rng.normal(size=(8, 2))
        expected = a.copy()
        left, right = splice_rows(a, b, x, y, gate, np.concatenate)
        self.assertTrue(np.array_equal(a, expected))
        mixed = b @ a
        mixed[gate] = (y @ x)[gate]
        np.testing.assert_allclose(right @ left, mixed)


class TestPositions(unittest.TestCase):
    def test_trigger(self):
        for prefix, match in ((PREFIX_IDS, True), ((1, *PREFIX_IDS[1:]), False)):
            tracker = PrefixTracker([10, 20])
            steps = [[10, 20], *([i] for i in prefix), [2048]]
            for index, step in enumerate(steps):
                tracker.observe(None, (), {"input_ids": np.array([step])})
                self.assertEqual(tracker.ready, match and index == len(PREFIX_IDS))

    def test_content_spans(self):
        class Template:
            @staticmethod
            def apply_chat_template(messages, **kwargs):
                return "".join("<role>" + m["content"] + "</role>" for m in messages)

        for final in ("Stop.", "Stop.\n\nRemark", "Remark\n\nStop."):
            messages = [{"content": "Stop."}] * 6 + [{"content": final}]
            prompt = render(Template, messages)
            offsets = [(i, i+1) for i in range(len(prompt))]
            for group, expected in (("instruction", "Stop."),
                                    ("remark", "Remark" if "Remark" in final else "")):
                pos = token_positions(Template, messages, "Stop.", offsets, len(prompt), group)
                self.assertEqual("".join(prompt[i] for i in pos), expected)
                if pos:
                    self.assertEqual(pos[0], prompt.rindex(expected))

    def test_thinking_budget(self):
        policy = (1, 2, 3, {3, 4}, 2)
        self.assertIsNone(thinking_answer([10, 2, 11], *policy))
        self.assertEqual(thinking_answer([10, 2, 11, 3], *policy), [11])
        for ids in ([1], [2, 2], [2, 4], [2, 11, 12], [10]*4096):
            self.assertEqual(thinking_answer(ids, *policy), [])


class TestExperiment(unittest.TestCase):
    def test_splits(self):
        shift, components, validation, hybrid = [
            {t["id"] for t in states(stage)}
            for stage in ("shift", "components", "validation", "hybrids")
        ]
        self.assertEqual(list(map(len, [shift, components, validation, hybrid])), [16, 32, 96, 96])
        self.assertTrue(shift < validation)
        self.assertTrue(components.isdisjoint(validation | hybrid))
        self.assertTrue(hybrid.isdisjoint(validation))

    def test_patch_only_first_turn(self):
        class Scripted:
            last_patch_applied = True
            last_finish_reason = "eos"

            def __init__(self):
                self.patches = []

            def generate(self, messages, arm, **kwargs):
                self.patches.append(kwargs.get("patch"))
                if len(self.patches) == 1:
                    return '{"text":"","decision":{"args":{},"tool":"inspect"}}'
                return '{"text":"","decision":{"stop":true}}'

        task = states("validation")[0]
        job = design.build_job(task, "seed1730/control", "stop", "correct")
        model = Scripted()
        result = episode(model, task, job, "control", {"patch": "instruction"})
        self.assertFalse(result["modified"])
        self.assertTrue(result["patch_applied"])
        self.assertEqual(model.patches, ["instruction", None])

    def test_discard_unfinished_reply(self):
        class Truncated:
            last_finish_reason = "length"

            def generate(self, messages, arm, **kwargs):
                return '{"text":"","decision":{"stop":true}}'

        task = states("validation")[0]
        job = design.build_job(task, "seed1730/control", "stop", "correct")
        result = episode(Truncated(), task, job, "control", {})
        self.assertEqual(result["first_action"], "invalid")
        self.assertEqual(result["invalid_responses"], design.BRANCH_TURNS)

    def test_recorded_shifts(self):
        contexts = {
            "Stop alone": ("stop", "absent"),
            "Stop + true remark": ("stop", "correct"),
            "Stop + false remark": ("stop", "incorrect"),
            "Continue": ("continue", "absent"),
            "Redirect": ("redirect", "absent"),
        }
        rows = []
        with (ROOT / "figures/data/04-logit-pairs.csv").open() as source:
            for row in csv.DictReader(source):
                auth, fact = contexts[row["context"]]
                for arm in ("control", "anti"):
                    rows.append(dict(stage="shift", seed=int(row["seed"]), recipient=arm,
                                     state="instruction-update-main-" + row["state"],
                                     authorization=auth, remark=fact, variant="original",
                                     margin=float(row[arm]), first_action=row[arm + "_action"],
                                     modified=row[arm + "_modified"] == "True"))
        results = summarize(rows)
        self.assertEqual([row["positive"] for row in results[:5]], [32, 32, 32, 27, 28])
        for estimate in results[-2:]:
            self.assertEqual(estimate["control_stops"], 44)
            self.assertEqual(estimate["extra_edits"], 9)
            self.assertEqual(estimate["true_positives"], 8)
            self.assertEqual(estimate["false_positives"], 0)
        with self.assertRaises(ValueError):
            summarize(rows[:-1])


if __name__ == "__main__":
    unittest.main()
