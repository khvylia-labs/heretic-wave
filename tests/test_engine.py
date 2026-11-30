# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

import tempfile
import unittest
from pathlib import Path

from heretic.engine import (
    EngineOperations,
    EvaluationResult,
    ExportResult,
    OptimizationResult,
    ReproductionResult,
    RunMode,
    RunRequest,
    evaluate,
    export_local_model,
    run_engine,
)


class RunEngineTests(unittest.TestCase):
    def test_cli_evaluation_helper_keeps_baseline_and_score_values(self) -> None:
        baseline = [("score", 1.0)]
        scores = [("score", 0.5)]

        class Evaluator:
            baseline_scores = baseline

            def get_scores(self) -> list[tuple[str, float]]:
                return scores

        result = evaluate(Evaluator())

        self.assertEqual(result.baseline_scores, tuple(baseline))
        self.assertEqual(result.scores, tuple(scores))

    def test_cli_evaluation_mode_runs_only_load_and_evaluation(self) -> None:
        events: list[str] = []
        evaluation = EvaluationResult(
            baseline_scores=(("score", 1.0),),
            scores=(("score", 0.5),),
        )
        operations = EngineOperations(
            load_model=lambda settings: events.append("load") or "small-model",
            evaluate_baseline=lambda settings, model: (
                events.append("evaluate") or evaluation
            ),
            optimize=None,
            reproduce=None,
            export=None,
        )

        result = run_engine(
            RunRequest(settings="quick", mode=RunMode.EVALUATE_ONLY), operations
        )

        self.assertEqual(events, ["load", "evaluate"])
        self.assertEqual(result.evaluation, evaluation)
        self.assertEqual(result.exports, ())

    def test_empty_optimization_result_stops_before_export(self) -> None:
        events: list[str] = []
        evaluation = EvaluationResult(baseline_scores=(), scores=())
        result = run_engine(
            RunRequest(settings="quick"),
            EngineOperations(
                load_model=lambda settings: "small-model",
                evaluate_baseline=lambda settings, model: evaluation,
                optimize=lambda settings, model, result: (
                    events.append("optimize") or None
                ),
                reproduce=lambda *args: self.fail("reproduction should not run"),
                export=lambda *args: self.fail("export should not run"),
            ),
        )

        self.assertEqual(events, ["optimize"])
        self.assertIsNone(result.optimization)
        self.assertEqual(result.exports, ())

    def test_shared_local_export_preserves_adapter_and_merged_contents(self) -> None:
        events: list[tuple[str, str]] = []

        class Saveable:
            def __init__(self, name: str) -> None:
                self.name = name

            def save_pretrained(self, destination: str, **kwargs: str) -> None:
                events.append((self.name, destination))
                target = Path(destination)
                target.mkdir(parents=True, exist_ok=True)
                if self.name == "adapter":
                    (target / "adapter_config.json").write_text('{"rank": 4}')
                    (target / "adapter_model.safetensors").write_bytes(b"weights")
                elif self.name == "merged":
                    (target / "config.json").write_text('{"model_type": "test"}')
                    (target / "model.safetensors").write_bytes(b"weights")

        class Model:
            model = Saveable("adapter")
            tokenizer = Saveable("tokenizer")
            processor = Saveable("processor")

            def get_merged_model(self) -> Saveable:
                return Saveable("merged")

        releases: list[str] = []
        model = Model()

        with tempfile.TemporaryDirectory() as directory:
            adapter_destination = str(Path(directory) / "adapter-dir")
            merged_destination = str(Path(directory) / "merged-dir")
            adapter_result = export_local_model(
                model=model,
                destination=adapter_destination,
                strategy="adapter",
                max_shard_size="1GB",
                release_memory=lambda: releases.append("released"),
                adapter_strategy="adapter",
            )
            merged_result = export_local_model(
                model=model,
                destination=merged_destination,
                strategy="merge",
                max_shard_size="1GB",
                release_memory=lambda: releases.append("released"),
                adapter_strategy="adapter",
            )

            self.assertTrue(
                (Path(adapter_destination) / "adapter_model.safetensors").is_file()
            )
            self.assertTrue((Path(merged_destination) / "model.safetensors").is_file())

        self.assertEqual(
            [name for name, _ in events],
            ["adapter", "merged", "tokenizer", "processor"],
        )
        self.assertTrue(Path(events[0][1]).name.startswith(".adapter-dir.tmp-"))
        self.assertTrue(Path(events[1][1]).name.startswith(".merged-dir.tmp-"))
        self.assertEqual(events[1][1], events[2][1])
        self.assertEqual(events[1][1], events[3][1])
        self.assertEqual(releases, ["released"])
        self.assertEqual(adapter_result.destination, adapter_destination)
        self.assertEqual(adapter_result.strategy, "adapter")
        self.assertEqual(merged_result.destination, merged_destination)
        self.assertEqual(merged_result.strategy, "merge")

    def test_engine_uses_the_cli_evaluation_and_export_operations(self) -> None:
        score = ("score", 0.5)
        baseline = ("score", 1.0)

        class Evaluator:
            def __init__(self) -> None:
                self.baseline_scores = [baseline]

            def get_scores(self) -> list[tuple[str, float]]:
                return [score]

        class Saveable:
            def __init__(self, name: str = "adapter") -> None:
                self.name = name

            def save_pretrained(self, destination: str, **kwargs: object) -> None:
                target = Path(destination)
                target.mkdir(parents=True, exist_ok=True)
                if self.name == "adapter":
                    (target / "adapter_config.json").write_text('{"rank": 4}')
                    (target / "adapter_model.safetensors").write_bytes(b"weights")

        class Model:
            model = Saveable("adapter")
            tokenizer = Saveable("tokenizer")
            processor = None

            def get_merged_model(self) -> Saveable:
                return Saveable("merged")

        with tempfile.TemporaryDirectory() as directory:
            destination = str(Path(directory) / "export-dir")
            operations = EngineOperations(
                load_model=lambda settings: Model(),
                evaluate_baseline=lambda settings, model: evaluate(Evaluator()),
                optimize=lambda settings, model, evaluation: OptimizationResult(
                    value="trial"
                ),
                reproduce=lambda *args: self.fail("reproduction should not run"),
                export=lambda settings, model, evaluation, operation: (
                    ExportResult(
                        value=export_local_model(
                            model=model,
                            destination=destination,
                            strategy="adapter",
                            max_shard_size="1GB",
                            release_memory=lambda: None,
                            adapter_strategy="adapter",
                        )
                    ),
                ),
            )

            result = run_engine(RunRequest(settings="quick"), operations)

            self.assertEqual(result.evaluation.baseline_scores, (baseline,))
            self.assertEqual(result.evaluation.scores, (score,))
            self.assertEqual(len(result.exports), 1)
            self.assertEqual(result.exports[0].value.destination, destination)

    def test_optimization_orders_operations_and_preserves_scores_for_export(
        self,
    ) -> None:
        events: list[str] = []
        baseline = (("score", 1.0),)
        scores = (("score", 0.5),)

        def load(settings: str) -> str:
            events.append(f"load:{settings}")
            return "small-model"

        def evaluate(settings: str, model: str) -> EvaluationResult[float]:
            events.append(f"baseline:{settings}:{model}")
            return EvaluationResult(baseline_scores=baseline, scores=scores)

        def optimize(
            settings: str,
            model: str,
            evaluation: EvaluationResult[float],
        ) -> OptimizationResult[str]:
            events.append(f"optimize:{settings}:{model}:{evaluation.scores}")
            return OptimizationResult(value="trial-1")

        def reproduce(*args: object) -> ReproductionResult[str]:
            raise AssertionError("reproduction should not run in optimization mode")

        def export(
            settings: str,
            model: str,
            evaluation: EvaluationResult[float],
            operation: OptimizationResult[str] | ReproductionResult[str],
        ) -> tuple[ExportResult[str], ...]:
            events.append(f"export:{settings}:{model}:{evaluation.scores}:{operation}")
            return (ExportResult(value="artifact.zip"),)

        result = run_engine(
            RunRequest(settings="quick"),
            EngineOperations(
                load_model=load,
                evaluate_baseline=evaluate,
                optimize=optimize,
                reproduce=reproduce,
                export=export,
            ),
        )

        self.assertEqual(
            events,
            [
                "load:quick",
                "baseline:quick:small-model",
                "optimize:quick:small-model:(('score', 0.5),)",
                "export:quick:small-model:(('score', 0.5),):OptimizationResult(value='trial-1')",
            ],
        )
        self.assertEqual(result.evaluation.baseline_scores, baseline)
        self.assertEqual(result.evaluation.scores, scores)
        self.assertEqual(result.exports, (ExportResult(value="artifact.zip"),))
        self.assertIsNotNone(result.optimization)
        self.assertIsNone(result.reproduction)

    def test_reproduction_skips_optimization_and_exports_the_same_evaluation(
        self,
    ) -> None:
        events: list[str] = []
        evaluation = EvaluationResult(
            baseline_scores=(("score", 1.0),),
            scores=(("score", 0.5),),
        )

        operations = EngineOperations(
            load_model=lambda settings: "small-model",
            evaluate_baseline=lambda settings, model: evaluation,
            optimize=lambda *args: self.fail("optimization should be skipped"),
            reproduce=lambda settings, model, result, information: (
                events.append(f"reproduce:{information}:{result.scores}")
                or ReproductionResult(value="restored-trial")
            ),
            export=lambda settings, model, result, operation: (
                events.append(f"export:{result.scores}:{operation.value}")
                or (ExportResult(value=(result.scores, operation.value)),)
            ),
        )

        result = run_engine(
            RunRequest(settings="quick", reproduction_information={"version": "4"}),
            operations,
        )

        self.assertEqual(
            events,
            [
                "reproduce:{'version': '4'}:(('score', 0.5),)",
                "export:(('score', 0.5),):restored-trial",
            ],
        )
        self.assertEqual(
            result.exports[0].value,
            ((("score", 0.5),), "restored-trial"),
        )
        self.assertIsNone(result.optimization)
        self.assertIsNotNone(result.reproduction)


if __name__ == "__main__":
    unittest.main()
