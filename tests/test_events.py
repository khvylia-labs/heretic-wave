# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SUPPORTED_CONFIG = ROOT / "tests/fixtures/compatibility/supported_older_config.toml"
MALFORMED_CONFIG = ROOT / "tests/fixtures/compatibility/malformed_config.toml"


def run_cli(
    *arguments: str,
    config: Path = SUPPORTED_CONFIG,
) -> subprocess.CompletedProcess[str]:
    environment = os.environ.copy()
    environment["HERETIC_CONFIG_FILE"] = str(config)
    environment["PYTHONPATH"] = str(ROOT / "src")
    return subprocess.run(
        [sys.executable, "-m", "heretic.main", *arguments],
        cwd=ROOT,
        env=environment,
        capture_output=True,
        text=True,
        timeout=20,
        check=False,
    )


class JsonlCliTests(unittest.TestCase):
    def test_check_config_emits_one_completion_event(self) -> None:
        result = run_cli("--check-config", "--event-format", "jsonl")

        self.assertEqual(result.returncode, 0, result.stderr)
        events = [json.loads(line) for line in result.stdout.splitlines()]
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0]["event"], "configuration.valid")
        self.assertIn("Configuration is valid.", result.stderr)

    def test_dry_run_cli_emits_a_parseable_event_sequence(self) -> None:
        result = run_cli("--dry-run", "--event-format", "jsonl")

        self.assertEqual(result.returncode, 0, result.stderr)
        events = [json.loads(line) for line in result.stdout.splitlines()]
        self.assertEqual(
            [event["event"] for event in events],
            [
                "run.started",
                "stage.started",
                "stage.completed",
                "stage.started",
                "stage.completed",
                "stage.started",
                "stage.progress",
                "stage.completed",
                "stage.started",
                "stage.completed",
                "run.completed",
            ],
        )
        run_ids = {event["run_id"] for event in events}
        self.assertEqual(len(run_ids), 1)
        self.assertEqual(events[-1]["final_path"], "<dry-run>/modified-model")
        self.assertTrue(
            all("progress" in event and "scores" in event for event in events)
        )
        progress = next(event for event in events if event["event"] == "stage.progress")
        self.assertEqual(progress["scores"]["current"][0]["value"], 0.5)
        self.assertIn("Synthetic run only", result.stderr)
        self.assertNotIn("Heretic Wave", result.stdout)

    def test_malformed_config_fails_without_waiting_for_input(self) -> None:
        result = run_cli(
            "--check-config",
            "--event-format",
            "jsonl",
            config=MALFORMED_CONFIG,
        )

        self.assertEqual(result.returncode, 2, result.stderr)
        events = [json.loads(line) for line in result.stdout.splitlines()]
        self.assertEqual(events[-1]["event"], "configuration.failed")
        self.assertIn("invalid toml", result.stderr.lower())

    def test_non_interactive_missing_action_fails_without_opening_menu(self) -> None:
        result = run_cli(
            "--non-interactive",
            "--event-format",
            "jsonl",
        )

        self.assertEqual(result.returncode, 2, result.stderr)
        events = [json.loads(line) for line in result.stdout.splitlines()]
        self.assertEqual(events[-1]["event"], "run.failed")
        self.assertIn("--model-action", result.stderr)

    def test_non_interactive_invalid_checkpoint_action_fails_early(self) -> None:
        result = run_cli(
            "--non-interactive",
            "--model-action",
            "save",
            "--save-directory",
            "./output/model",
            "--export-strategy",
            "adapter",
            "--trial-index",
            "0",
            "--checkpoint-action",
            "discard",
            "--event-format",
            "jsonl",
        )

        self.assertEqual(result.returncode, 2, result.stderr)
        events = [json.loads(line) for line in result.stdout.splitlines()]
        self.assertEqual(events[-1]["event"], "run.failed")
        self.assertIn("--checkpoint-action", result.stderr)

    def test_damaged_checkpoint_is_preserved_even_on_restart(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            checkpoint_dir = root / "checkpoints"
            checkpoint_dir.mkdir()
            config = root / "config.toml"
            config.write_text(
                'model = "organization/model"\n'
                f'study_checkpoint_dir = "{checkpoint_dir}"\n',
                encoding="utf-8",
            )
            journal = checkpoint_dir / "organization--model.jsonl"
            original_contents = b"{damaged journal line\n"
            journal.write_bytes(original_contents)

            result = run_cli("--checkpoint-action", "restart", config=config)

            self.assertEqual(result.returncode, 1, result.stderr)
            self.assertIn(
                "was preserved for diagnosis",
                " ".join((result.stdout + result.stderr).split()),
            )
            self.assertEqual(journal.read_bytes(), original_contents)

    def test_continue_requires_an_existing_checkpoint(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            checkpoint_dir = root / "checkpoints"
            config = root / "config.toml"
            config.write_text(
                'model = "organization/model"\n'
                f'study_checkpoint_dir = "{checkpoint_dir}"\n',
                encoding="utf-8",
            )

            result = run_cli("--checkpoint-action", "continue", config=config)

            self.assertEqual(result.returncode, 2, result.stdout + result.stderr)
            self.assertIn("no checkpoint exists", result.stdout + result.stderr)


if __name__ == "__main__":
    unittest.main()
