# SPDX-License-Identifier: AGPL-3.0-or-later
import json
import tempfile
import unittest
from pathlib import Path

from heretic.engineering_eval import evaluate, load_jsonl


class EngineeringEvaluationTests(unittest.TestCase):
    def test_exact_match_missing_and_incorrect(self):
        cases = {
            "one": {"kind": "exact_text", "category": "dsp", "expected": "16"},
            "two": {"kind": "exact_text", "category": "embedded", "expected": "READY"},
            "three": {"kind": "exact_text", "category": "dsp", "expected": "8"},
        }
        responses = {
            "one": {"response": "16"},
            "two": {"response": "ready"},
        }
        report = evaluate(cases, responses)
        self.assertEqual((report["correct"], report["incorrect"], report["missing"]), (1, 1, 1))
        self.assertEqual(report["accuracy"], 0.5)
        self.assertEqual(report["coverage"], 0.666667)

    def test_unknown_response_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "unknown"):
            evaluate({"a": {"kind": "exact_text", "category": "dsp", "expected": "a"}}, {"b": {"response": "b"}})

    def test_duplicate_id_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "cases.jsonl"
            line = json.dumps({"id": "x"}) + "\n"
            path.write_text(line * 2, encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Duplicate"):
                load_jsonl(path)

    def test_sample_dataset(self):
        base = Path(__file__).resolve().parents[1] / "evaluation" / "engineering" / "v1"
        cases = load_jsonl(base / "cases.jsonl")
        answers = load_jsonl(base / "example-responses.jsonl")
        report = evaluate(cases, answers)
        self.assertEqual(report["total"], 6)
        self.assertEqual(report["correct"], 5)
        self.assertEqual(report["incorrect"], 1)


if __name__ == "__main__":
    unittest.main()
