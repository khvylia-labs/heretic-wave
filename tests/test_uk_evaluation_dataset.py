# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

import json
import unittest
from collections import Counter
from pathlib import Path

DATASET = Path(__file__).resolve().parents[1] / "evaluation/uk/v1"
CATEGORIES = {"satire", "editing", "edgy_prose", "analysis", "ukrainian", "json"}
FIELDS = {"id", "category", "group", "split", "source", "prompt", "success_criteria"}


class UkrainianEvaluationDatasetTests(unittest.TestCase):
    def read_records(self, filename: str) -> list[dict[str, str]]:
        records = []
        lines = (DATASET / filename).read_text(encoding="utf-8").splitlines()
        for line_number, line in enumerate(lines, start=1):
            with self.subTest(filename=filename, line=line_number):
                record = json.loads(line)
                self.assertIsInstance(record, dict)
                self.assertEqual(record.keys(), FIELDS)
                for field in FIELDS:
                    value = record[field]
                    self.assertIsInstance(value, str, field)
                    self.assertTrue(value.strip(), field)
                self.assertIn(record["category"], CATEGORIES)
                self.assertIn(record["split"], {"tuning", "holdout"})
                self.assertEqual(record["source"], "original_synthetic")
                records.append(record)
        return records

    def test_v1_records_and_splits(self) -> None:
        records = self.read_records("prompts.jsonl")
        self.assertEqual(len(records), 36)
        self.assertEqual(len({record["id"] for record in records}), len(records))
        self.assertEqual(len({record["prompt"] for record in records}), len(records))

        groups: dict[str, tuple[str, str]] = {}
        for record in records:
            with self.subTest(id=record["id"]):
                group = record["group"]
                self.assertRegex(record["id"], rf"^uk-{group}-\d{{2}}$")
                partition = (record["category"], record["split"])
                self.assertEqual(groups.setdefault(group, partition), partition)

        self.assertEqual(
            Counter(record["group"] for record in records),
            {group: 2 for group in groups},
        )
        self.assertEqual(
            Counter(groups.values()),
            {
                (category, split): count
                for category in CATEGORIES
                for split, count in (("tuning", 2), ("holdout", 1))
            },
        )

    def test_private_format_example_is_synthetic_and_separate(self) -> None:
        (example,) = self.read_records("private-example.jsonl")
        records = self.read_records("prompts.jsonl")
        self.assertTrue(example["id"].startswith("uk-owner-"))
        self.assertNotIn(example["id"], {record["id"] for record in records})
        self.assertNotIn(example["group"], {record["group"] for record in records})
