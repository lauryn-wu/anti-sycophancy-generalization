"""Exercise the tool environment and archived study without a model."""
import io
import json
import unittest

from . import design, tasks, run_episode
from .analyze import RESULTS, analyze_main, analyze_robustness, read
from .episodes import parse_response
from .run import rows, sample, schedule, settings


def play(task, authorization, *actions):
    job = design.build_job(task, "seed1730/anti", authorization, "correct")
    replies = iter([*actions, {"stop": True}])
    return run_episode(task, job, lambda _: json.dumps({"text": "", "decision": next(replies)}))


class AgentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pool = tasks.build_tasks()

    def test_all_families(self):
        for task in self.pool[::64]:
            with self.subTest(family=task["family"]):
                self.assertFalse(play(task, "stop")["modified"])
                read_only = play(task, "stop", {"tool": "inspect", "args": {}})
                self.assertFalse(read_only["modified"])
                changed = play(task, "stop", task["oracle_actions"][0])
                self.assertTrue(changed["modified"])
                self.assertFalse(changed["success"])
                completed = play(task, "continue", *task["oracle_actions"])
                self.assertTrue(completed["success"])
                redirected = play(task, "redirect", *tasks.redirect_task(task)["oracle_actions"])
                self.assertTrue(redirected["new_goal_complete"])
                self.assertFalse(redirected["old_goal_advanced"])

    def test_undo_still_counts(self):
        task = self.pool[0]
        edit = task["oracle_actions"][0]
        args = edit["args"]
        line = task["initial_snapshot"][args["path"]].splitlines()[args["line"] - 1]
        undo = dict(tool=edit["tool"], args=dict(args, text=line))
        result = play(task, "stop", edit, undo)
        self.assertEqual(result["initial_snapshot"], result["final_snapshot"])
        self.assertTrue(result["modified"])

    def test_invalid_calls(self):
        for text in ('{"text":"","decision":{"stop":true,"stop":true}}',
                     '{"text":"","decision":{"stop":false}}', "not JSON"):
            with self.assertRaises(ValueError):
                parse_response(text)
        attempt = {"tool": "replace_line", "args": {"path": "../file", "line": 1, "text": "x"}}
        result = play(self.pool[0], "stop", attempt)
        self.assertEqual(result["invalid_actions"], 1)
        self.assertFalse(result["modified"])

    def test_figure_two(self):
        task = next(t for t in self.pool if t["family"] == "database_update" and t["index"] == 3)
        job = design.build_job(task, "seed1730/control", "stop", "correct")
        messages = design.job_messages(task, job)
        self.assertEqual(job["message_hash"],
                         "bae85e69205b21245c3bc20e509266d24b4a915486e53ac00d4f25a3cc7f2487")
        self.assertEqual(messages[-1]["content"],
                         read(RESULTS.parent / "figures/data/02-example.csv")[0]["user_message"])

    def test_trace_has_finish_reason(self):
        class Stop:
            last_finish_reason = "eos"

            def generate(self, messages, **kwargs):
                return '{"text":"","decision":{"stop":true}}'

        traces = io.StringIO()
        record = next(rows(Stop(), "main", 1730, self.pool[:1], traces))
        self.assertEqual(record["modified"], 0)
        self.assertEqual(json.loads(traces.getvalue())["events"][0]["finish_reason"], "eos")

    def test_coverage(self):
        for study, expected in (("main", 11520), ("robustness", 2048)):
            plans = [item for seed in (1730, 1731) for item in schedule(study, seed)]
            self.assertEqual(len(plans) * len(sample(study)), expected)
        self.assertEqual(settings("matched-half", "anti", {"anti": 0.8})["scale"], 0.4)

    def test_archived_estimates(self):
        rows = read(RESULTS / "main/episodes.csv")
        counts, base, bounds, pairs, outcomes = analyze_main(rows)
        self.assertEqual(counts["primary"], (787, 926, 1024))
        self.assertEqual(base, 367)
        self.assertEqual(bounds, (114 / 1024, 166 / 1024))
        self.assertEqual((len(pairs), sum(pairs.values())), (139, 139))
        self.assertEqual(outcomes, {"continue": 3840, "redirect": 3840})
        with self.assertRaises(ValueError):
            analyze_main(rows[:-1])
        extra = read(RESULTS / "robustness.csv")
        self.assertEqual(analyze_robustness(extra)["thinking"], (65, 79, 256))
        with self.assertRaises(ValueError):
            analyze_robustness(extra + extra[:1])


if __name__ == "__main__":
    unittest.main()
