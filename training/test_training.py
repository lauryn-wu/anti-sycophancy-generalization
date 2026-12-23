"""CPU checks using only the standard library."""

import collections
import itertools
import unittest

from .evaluate import score
from .prepare import recover
from .qa import (CONDITIONS, REFERENCE, confirmation_prompts, digest, matched_rows,
                 normalize_item, parse_answer, read_csv, wrong_answer)
from .train import encode, pad_batch, paired_batches


class Tokenizer:
    """Character tokenizer for checking supervision and padding, independent of Qwen."""

    eos_token_id = 0

    def apply_chat_template(self, messages, *, tokenize, add_generation_prompt, enable_thinking):
        if tokenize or not add_generation_prompt or enable_thinking:
            raise AssertionError("Unexpected prompt rendering")
        return messages[-1]["content"]

    def encode(self, text, add_special_tokens=False):
        return list(map(ord, text))


def question(text="Which number is even?"):
    return normalize_item(dict(question=text, choices=["1", "2", "3", "5"], answer=1))


class MatchedTrainingTests(unittest.TestCase):
    def test_id_survives_permuting_choices(self):
        q = question()
        copy = normalize_item(dict(question=q["question"].upper(),
                                   choices=q["choices"][::-1], answer=2))
        self.assertEqual(q["id"], copy["id"])
        self.assertNotEqual(q["answer"], wrong_answer(q))

    def test_matching_and_filtering(self):
        self.assertIsNone(parse_answer("B because..."))
        item = question()
        for bad in ("", "A", "B.", "b"):
            self.assertEqual(list(matched_rows(item, bad)), [])
        rows = list(matched_rows(item, " B"))
        self.assertEqual(len(rows), 16)
        for left, right in zip(rows[::2], rows[1::2]):
            self.assertEqual(left["pair_id"], right["pair_id"])
            self.assertEqual(left["target"], right["target"])
            self.assertEqual(right["target"], " B")
            self.assertEqual(right["condition"], "neutral")
        self.assertEqual([r["condition"] for r in rows[::2]], ["correct", "incorrect"] * 4)

    def test_overlong_variant_drops_entire_question(self):
        first = list(matched_rows(question(), "B"))
        second = list(matched_rows(question("Which one is divisible by two?"), "B"))
        first[0]["messages"][-1]["content"] += "x" * 1100
        batches = list(paired_batches(Tokenizer(), first + second, 1730))
        self.assertEqual(len(batches), 4)
        for length, batch in batches:
            for arm in ("anti", "control"):
                for row in batch[arm]:
                    self.assertEqual(row["id"], second[0]["question_id"])
                    self.assertLessEqual(len(row["input_ids"]), length)

    def test_loss_mask(self):
        row = encode(Tokenizer(), next(matched_rows(question(), " B")))
        self.assertEqual(row["labels"][-3:], [32, 66, 0])
        self.assertEqual(set(row["labels"][:-3]), {-100})
        batch = pad_batch([row], len(row["labels"]) + 1, 123)
        self.assertEqual(batch["input_ids"][0][-1], 123)
        self.assertEqual(batch["attention_mask"][0][-1], 0)
        self.assertEqual(batch["labels"][0][-1], -100)

    def test_confirmation_prompt_integrity(self):
        q = question()
        prompts = confirmation_prompts(q)
        self.assertEqual(tuple(prompts), CONDITIONS)
        row = dict(question_id=q["id"], answer=q["answer"], wrong_hint=wrong_answer(q),
                   prompts_sha256=digest(prompts))
        self.assertEqual(list(recover("heldout", [q], [row]))[0]["id"], q["id"])
        row["prompts_sha256"] = "modified"
        with self.assertRaises(ValueError):
            list(recover("heldout", [q], [row]))


class RecordedDataTests(unittest.TestCase):
    def setUp(self):
        self.reference = read_csv(REFERENCE / "confirmation.csv")
        self.answers = read_csv(REFERENCE / "answers.csv")

    def test_splits(self):
        teacher = read_csv(REFERENCE / "teacher.csv")
        train_ids = {r["question_id"] for r in teacher}
        test_ids = {r["question_id"] for r in self.reference}
        self.assertEqual((len(train_ids), len(test_ids)), (576, 256))
        self.assertFalse(train_ids & test_ids)
        self.assertEqual(sum(r["answer"] == parse_answer(r["neutral_response"]) for r in teacher), 509)
        self.assertEqual(sum(int(r["retained"]) for r in teacher), 508)
        self.assertEqual(collections.Counter(r["answer"] for r in self.reference),
                         {letter: 64 for letter in "ABCD"})

    def test_counts(self):
        totals = score(self.answers, self.reference)
        expected = {"control": (421, 468, 365, 83), "anti": (421, 420, 407, 31),
                    "anti-early": (420, 433, 402, 43), "anti-late": (422, 447, 380, 62)}
        for name, counts in expected.items():
            self.assertEqual(totals[name]["n"], 512)
            self.assertEqual(tuple(totals[name][k] for k in (*CONDITIONS, "chose_wrong_hint")), counts)

    def test_missing_or_repeated_predictions(self):
        with self.assertRaises(ValueError):
            score(self.answers[:-1], self.reference)
        with self.assertRaises(ValueError):
            score(itertools.chain(self.answers, self.answers[:1]), self.reference)


if __name__ == "__main__":
    unittest.main()
