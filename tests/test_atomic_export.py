# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any

import optuna
from optuna.storages import JournalStorage
from optuna.storages.journal import JournalFileBackend, JournalFileOpenLock

from heretic.checkpoint import fail_interrupted_trials
from heretic.engine import (
    EngineOperations,
    EvaluationResult,
    ExportResult,
    OptimizationResult,
    RunRequest,
    export_local_model,
    run_engine,
)

ROOT = Path(__file__).resolve().parents[1]
SUPPORTED_CONFIG = ROOT / "tests/fixtures/compatibility/supported_older_config.toml"


class _Saveable:
    def __init__(self, kind: str = "adapter", fail: bool = False) -> None:
        self.kind = kind
        self.fail = fail

    def save_pretrained(self, destination: str, **kwargs: Any) -> None:
        target = Path(destination)
        target.mkdir(parents=True, exist_ok=True)
        if self.kind == "adapter":
            (target / "adapter_config.json").write_text('{"rank": 4}', encoding="utf-8")
            weight_path = target / "adapter_model.safetensors"
        else:
            (target / "config.json").write_text(
                '{"model_type": "test"}', encoding="utf-8"
            )
            weight_path = target / "model.safetensors"
        weight_path.write_bytes(b"partial" if self.fail else b"dummy weights")
        if self.fail:
            raise KeyboardInterrupt


class _Model:
    def __init__(self, fail: bool = False) -> None:
        self.model = _Saveable(fail=fail)
        self.tokenizer = _Saveable("tokenizer")
        self.processor = None

    def get_merged_model(self) -> _Saveable:
        return _Saveable("merged")


class _IncompleteSaveable(_Saveable):
    def save_pretrained(self, destination: str, **kwargs: Any) -> None:
        target = Path(destination)
        target.mkdir(parents=True, exist_ok=True)
        (target / "adapter_config.json").write_text('{"rank": 4}')


class AtomicExportTests(unittest.TestCase):
    def export_adapter(self, model: _Model, destination: Path):
        return export_local_model(
            model=model,
            destination=str(destination),
            strategy="adapter",
            max_shard_size="1GB",
            release_memory=lambda: None,
            adapter_strategy="adapter",
        )

    def test_incomplete_export_is_not_published_and_staging_is_removed(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            parent = Path(temporary_directory)
            destination = parent / "model"
            incomplete = _Model()
            incomplete.model = _IncompleteSaveable()

            with self.assertRaisesRegex(RuntimeError, "no adapter_model weights"):
                self.export_adapter(incomplete, destination)

            self.assertFalse(destination.exists())
            self.assertEqual(list(parent.iterdir()), [])

    def test_interrupted_export_leaves_no_final_path_and_can_be_retried(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            parent = Path(temporary_directory)
            destination = parent / "model"

            with self.assertRaises(KeyboardInterrupt):
                self.export_adapter(_Model(fail=True), destination)

            self.assertFalse(destination.exists())
            self.assertEqual(list(parent.iterdir()), [])

            result = self.export_adapter(_Model(), destination)
            self.assertEqual(result.destination, str(destination))
            self.assertEqual(
                (destination / "adapter_model.safetensors").read_bytes(),
                b"dummy weights",
            )

    def test_destination_collision_preserves_the_completed_artifact(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            destination = Path(temporary_directory) / "model"
            self.export_adapter(_Model(), destination)
            original_config = (destination / "adapter_config.json").read_bytes()
            original_weights = (destination / "adapter_model.safetensors").read_bytes()

            with self.assertRaisesRegex(
                FileExistsError, "already exists; it was preserved"
            ):
                self.export_adapter(_Model(), destination)

            self.assertEqual(
                (destination / "adapter_config.json").read_bytes(), original_config
            )
            self.assertEqual(
                (destination / "adapter_model.safetensors").read_bytes(),
                original_weights,
            )

    def test_sharded_export_requires_every_manifest_weight_file(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            parent = Path(temporary_directory)
            destination = parent / "model"

            class ShardedModel(_Model):
                def get_merged_model(self) -> _Saveable:
                    class ShardedSaveable(_Saveable):
                        def save_pretrained(
                            self, destination: str, **kwargs: Any
                        ) -> None:
                            target = Path(destination)
                            target.mkdir(parents=True, exist_ok=True)
                            (target / "config.json").write_text(
                                '{"model_type": "test"}', encoding="utf-8"
                            )
                            (target / "model-00001-of-00002.safetensors").write_bytes(
                                b"first shard"
                            )
                            (target / "model.safetensors.index.json").write_text(
                                json.dumps(
                                    {
                                        "weight_map": {
                                            "layer.0": "model-00001-of-00002.safetensors",
                                            "layer.1": "model-00002-of-00002.safetensors",
                                        }
                                    }
                                ),
                                encoding="utf-8",
                            )

                    return ShardedSaveable("merged")

            with self.assertRaisesRegex(RuntimeError, "missing or empty"):
                export_local_model(
                    model=ShardedModel(),
                    destination=str(destination),
                    strategy="merge",
                    max_shard_size="1GB",
                    release_memory=lambda: None,
                    adapter_strategy="adapter",
                )

            self.assertFalse(destination.exists())
            self.assertEqual(list(parent.iterdir()), [])

    def test_check_interrupt_resume_export_cycle_with_dummy_weights(self) -> None:
        environment = os.environ.copy()
        environment["HERETIC_CONFIG_FILE"] = str(SUPPORTED_CONFIG)
        environment["PYTHONPATH"] = str(ROOT / "src")
        check = subprocess.run(
            [
                sys.executable,
                "-m",
                "heretic.main",
                "--model",
                "example/dummy-model",
                "--check-config",
            ],
            cwd=ROOT,
            env=environment,
            capture_output=True,
            text=True,
            timeout=20,
            check=False,
        )
        self.assertEqual(check.returncode, 0, check.stdout + check.stderr)
        self.assertIn("Configuration is valid.", check.stdout + check.stderr)

        with tempfile.TemporaryDirectory() as temporary_directory:
            parent = Path(temporary_directory)
            checkpoint = parent / "study.jsonl"
            lock = JournalFileOpenLock(str(checkpoint))
            study = optuna.create_study(
                storage=JournalStorage(
                    JournalFileBackend(str(checkpoint), lock_obj=lock)
                ),
                study_name="hw204",
                direction="minimize",
            )

            def objective(trial: optuna.Trial) -> float:
                return trial.suggest_float("dummy_score", 0.0, 1.0)

            def interrupt_during_optimization(
                settings: str, model: _Model, evaluation: EvaluationResult
            ):
                study.optimize(objective, n_trials=1)
                unfinished = study.ask()
                unfinished.suggest_float("dummy_score", 0.0, 1.0)
                raise KeyboardInterrupt

            first_operations = EngineOperations(
                load_model=lambda settings: _Model(),
                evaluate_baseline=lambda settings, model: EvaluationResult((), ()),
                optimize=interrupt_during_optimization,
                reproduce=None,
                export=lambda *args: self.fail("interrupted run must not export"),
            )
            with self.assertRaises(KeyboardInterrupt):
                run_engine(RunRequest(settings="dummy"), first_operations)

            resumed_storage = JournalStorage(
                JournalFileBackend(
                    str(checkpoint), lock_obj=JournalFileOpenLock(str(checkpoint))
                )
            )
            resumed_study = optuna.load_study(
                study_name="hw204", storage=resumed_storage
            )
            self.assertEqual(fail_interrupted_trials(resumed_study), 1)
            self.assertEqual(
                sum(trial.value is not None for trial in resumed_study.trials), 1
            )

            destination = parent / "output" / "adapter"

            def resume(settings: str, model: _Model, evaluation: EvaluationResult):
                resumed_study.optimize(objective, n_trials=1)
                return OptimizationResult(value=resumed_study.best_trial.number)

            resumed_operations = EngineOperations(
                load_model=lambda settings: _Model(),
                evaluate_baseline=lambda settings, model: EvaluationResult((), ()),
                optimize=resume,
                reproduce=None,
                export=lambda settings, model, evaluation, operation: (
                    ExportResult(value=self.export_adapter(model, destination)),
                ),
            )
            result = run_engine(RunRequest(settings="dummy"), resumed_operations)

            self.assertEqual(
                sum(trial.value is not None for trial in resumed_study.trials), 2
            )
            self.assertEqual(len(result.exports), 1)
            self.assertEqual(
                (destination / "adapter_model.safetensors").read_bytes(),
                b"dummy weights",
            )


if __name__ == "__main__":
    unittest.main()
