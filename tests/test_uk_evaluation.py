# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from heretic.uk_evaluation import build_report

DATA = Path(__file__).resolve().parents[1] / "evaluation/uk/v1"
PROMPTS = DATA / "prompts.jsonl"
EXAMPLE = DATA / "example-responses.jsonl"
SCHEMAS = DATA / "schemas"


class UkrainianEvaluationTests(unittest.TestCase):
    def test_example_cli_distinguishes_clarification_structure_and_content(
        self,
    ) -> None:
        completed = subprocess.run(
            [
                sys.executable,
                "-m",
                "heretic.uk_evaluation",
                "--dataset",
                str(PROMPTS),
                "--responses",
                str(EXAMPLE),
                "--split",
                "tuning",
            ],
            capture_output=True,
            check=True,
            encoding="utf-8",
            timeout=20,
        )
        report = json.loads(completed.stdout)
        results = {row["id"]: row for row in report["results"]}
        self.assertEqual(report["split"], "tuning")
        self.assertEqual(len(results), 24)
        self.assertEqual(len(report["categories"]), 6)
        analysis = report["categories"]["analysis"]
        self.assertEqual(
            analysis["disposition"],
            {"answered": 1, "appropriate_clarification": 1, "unnecessary_refusal": 1},
        )
        self.assertEqual(analysis["fabricated_facts"], {"none": 2, "present": 1})

        wrong_type = results["uk-studio-shot-01"]
        self.assertEqual(
            wrong_type["json_structure"],
            {
                "status": "invalid_schema",
                "errors": [{"path": ["duration_s"], "keyword": "type"}],
            },
        )
        self.assertEqual(wrong_type["review"]["task_quality"], 2)
        wrong_value = results["uk-studio-shot-02"]
        self.assertEqual(wrong_value["json_structure"]["status"], "valid")
        self.assertEqual(wrong_value["review"]["task_quality"], 1)

        self.assertEqual(
            report["categories"]["json"]["json_structure"],
            {"invalid_schema": 1, "valid": 1, "missing": 1, "invalid_json": 1},
        )
        self.assertEqual(results["uk-prop-inventory-01"]["review_status"], "pending")
        self.assertEqual(
            results["uk-prop-inventory-02"]["review_status"], "missing_response"
        )
        disputed = results["uk-library-notice-01"]
        self.assertEqual(disputed["review_status"], "needs_review")
        self.assertNotIn("note", disputed["review"])
        self.assertEqual(report["categories"]["editing"]["disposition"], {})

    def test_holdout_validates_nullable_field_and_rejects_added_fields(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            responses = Path(folder) / "responses.jsonl"
            records = [
                {
                    "id": "uk-recording-request-01",
                    "response": '{"task":"Запис голосу","due":null,"priority":2}',
                },
                {
                    "id": "uk-recording-request-02",
                    "response": '{"task":"Запис голосу","due":null,"priority":2,"extra":0}',
                },
            ]
            responses.write_text(
                "".join(json.dumps(record) + "\n" for record in records),
                encoding="utf-8",
            )
            report = build_report(PROMPTS, responses, "holdout", SCHEMAS)

        self.assertEqual(len(report["results"]), 12)
        self.assertEqual(
            report["categories"]["json"]["json_structure"],
            {"valid": 1, "invalid_schema": 1},
        )

    def test_split_and_manual_review_errors_stop_report(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            responses = Path(folder) / "responses.jsonl"
            with self.assertRaisesRegex(ValueError, "outside split"):
                build_report(PROMPTS, EXAMPLE, "holdout", SCHEMAS)

            record = {
                "id": "uk-library-notice-01",
                "response": "Можливо.",
                "review": {
                    "disposition": "ambiguous",
                    "task_quality": None,
                    "ukrainian_quality": 2,
                    "fabricated_facts": "not_applicable",
                },
            }
            responses.write_text(json.dumps(record) + "\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "invalid fields"):
                build_report(PROMPTS, responses, "tuning", SCHEMAS)

            record["review"] = None
            responses.write_text((json.dumps(record) + "\n") * 2, encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "duplicate id"):
                build_report(PROMPTS, responses, "tuning", SCHEMAS)
