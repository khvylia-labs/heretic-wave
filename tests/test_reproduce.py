# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

import json
import unittest
from pathlib import Path
from typing import Any, cast

from heretic.reproduce import (
    ReproductionFormatError,
    load_reproduction_information,
    normalize_reproduction_requirements,
)

FIXTURES = Path(__file__).parent / "fixtures" / "compatibility"


class ReproductionCompatibilityTests(unittest.TestCase):
    def test_loads_supported_v4_manifest_without_discarding_extra_history(self) -> None:
        path = FIXTURES / "reproduce_v4.json"

        manifest = load_reproduction_information(str(path))

        self.assertEqual(manifest["version"], "4")
        extra_fields = cast(dict[str, Any], manifest)
        self.assertEqual(
            extra_fields["historical_note"], {"source": "fixture", "retained": True}
        )

    def test_rejects_older_manifest_with_version_path_and_migration_route(self) -> None:
        path = FIXTURES / "reproduce_v3.json"

        with self.assertRaisesRegex(
            ReproductionFormatError,
            r"version '3'.*reproduce_v3.json.*docs/reproducibility_compatibility.md",
        ):
            load_reproduction_information(str(path))

    def test_malformed_json_error_includes_path_and_location(self) -> None:
        path = FIXTURES / "malformed_reproduce.json"

        with self.assertRaisesRegex(
            ReproductionFormatError,
            r"Invalid JSON.*malformed_reproduce.json.*line 4, column 1",
        ):
            load_reproduction_information(str(path))

    def test_invalid_v4_shape_reports_version_path_and_broken_fields(self) -> None:
        path = FIXTURES / "reproduce_v4_missing_fields.json"

        with self.assertRaisesRegex(
            ReproductionFormatError,
            r"Invalid reproduce.json version 4.*reproduce_v4_missing_fields.json.*environment.heretic must be dict",
        ):
            load_reproduction_information(str(path))

    def test_optuna_journal_is_not_treated_as_a_manifest(self) -> None:
        path = FIXTURES / "optuna_journal.jsonl"

        with self.assertRaisesRegex(
            ReproductionFormatError,
            r"no reproduce.json format version.*Optuna study journals",
        ):
            load_reproduction_information(str(path))

    def test_missing_local_file_reports_its_path(self) -> None:
        path = FIXTURES / "missing.json"

        with self.assertRaisesRegex(
            ReproductionFormatError, r"Could not read reproduction file.*missing.json"
        ):
            load_reproduction_information(str(path))

    def test_requirement_normalization_does_not_mutate_historical_manifest(
        self,
    ) -> None:
        manifest = {
            "environment": {
                "requirements": {
                    "heretic-llm": "1.4.0",
                    "optuna": "5.0.0",
                    "historical-extra": "kept",
                },
                "heretic": {"version": "1.4.0", "metadata": {"type": "pypi"}},
                "pytorch_version": "2.6.0",
            }
        }
        original = json.loads(json.dumps(manifest))

        comparison = normalize_reproduction_requirements(manifest)

        self.assertEqual(manifest, original)
        self.assertIn("heretic-llm", manifest["environment"]["requirements"])
        self.assertEqual(comparison["heretic-wave"], "1.4.0")
        self.assertEqual(comparison["historical-extra"], "kept")
        self.assertNotIn("heretic-llm", comparison)


if __name__ == "__main__":
    unittest.main()
