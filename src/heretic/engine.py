# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

"""Callable run engine, independent of the interactive CLI and ML libraries."""

import json
import os
import shutil
import tempfile
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any, Generic, Protocol, TypeVar

SettingsT = TypeVar("SettingsT")
ModelT = TypeVar("ModelT")
ScoreT = TypeVar("ScoreT")
EvaluatorScoreT_co = TypeVar("EvaluatorScoreT_co", covariant=True)
OptimizationT = TypeVar("OptimizationT")
ReproductionT = TypeVar("ReproductionT")
ExportT = TypeVar("ExportT")
ReproductionInfoT = TypeVar("ReproductionInfoT")


class RunMode(str, Enum):
    RUN = "run"
    EVALUATE_ONLY = "evaluate_only"


class EvaluatorPort(Protocol[EvaluatorScoreT_co]):
    @property
    def baseline_scores(self) -> Sequence[tuple[str, EvaluatorScoreT_co]]: ...

    def get_scores(self) -> Sequence[tuple[str, EvaluatorScoreT_co]]: ...


@dataclass(frozen=True)
class EvaluationResult(Generic[ScoreT]):
    """Scores from one evaluation and the baseline used to compare them."""

    baseline_scores: tuple[tuple[str, ScoreT], ...]
    scores: tuple[tuple[str, ScoreT], ...]
    context: Any | None = None


@dataclass(frozen=True)
class OptimizationResult(Generic[OptimizationT]):
    """Explicit outcome of the optimization operation."""

    value: OptimizationT


@dataclass(frozen=True)
class ReproductionResult(Generic[ReproductionT]):
    """Explicit outcome of the reproduction operation."""

    value: ReproductionT


@dataclass(frozen=True)
class ExportResult(Generic[ExportT]):
    """Explicit outcome of one export operation."""

    value: ExportT


@dataclass(frozen=True)
class RunRequest(Generic[SettingsT, ReproductionInfoT]):
    """Inputs to one engine run. A manifest selects reproduction mode."""

    settings: SettingsT
    reproduction_information: ReproductionInfoT | None = None
    mode: RunMode = RunMode.RUN


@dataclass(frozen=True)
class RunResult(Generic[ModelT, ScoreT, OptimizationT, ReproductionT, ExportT]):
    """Values produced by the ordered run operations."""

    model: ModelT
    evaluation: EvaluationResult[ScoreT]
    optimization: OptimizationResult[OptimizationT] | None
    reproduction: ReproductionResult[ReproductionT] | None
    exports: tuple[ExportResult[ExportT], ...]


@dataclass(frozen=True)
class EngineOperations(
    Generic[
        SettingsT,
        ModelT,
        ScoreT,
        OptimizationT,
        ReproductionT,
        ExportT,
        ReproductionInfoT,
    ]
):
    """Runtime dependencies for loading, evaluating, optimizing, reproducing and exporting."""

    load_model: Callable[[SettingsT], ModelT]
    evaluate_baseline: Callable[[SettingsT, ModelT], EvaluationResult[ScoreT]]
    optimize: (
        Callable[
            [SettingsT, ModelT, EvaluationResult[ScoreT]],
            OptimizationResult[OptimizationT] | None,
        ]
        | None
    )
    reproduce: (
        Callable[
            [SettingsT, ModelT, EvaluationResult[ScoreT], ReproductionInfoT],
            ReproductionResult[ReproductionT],
        ]
        | None
    )
    export: (
        Callable[
            [
                SettingsT,
                ModelT,
                EvaluationResult[ScoreT],
                OptimizationResult[OptimizationT] | ReproductionResult[ReproductionT],
            ],
            tuple[ExportResult[ExportT], ...],
        ]
        | None
    )


class RunEngine(
    Generic[
        SettingsT,
        ModelT,
        ScoreT,
        OptimizationT,
        ReproductionT,
        ExportT,
        ReproductionInfoT,
    ]
):
    """Own operation order while delegating model-specific work through injected functions."""

    def __init__(
        self,
        operations: EngineOperations[
            SettingsT,
            ModelT,
            ScoreT,
            OptimizationT,
            ReproductionT,
            ExportT,
            ReproductionInfoT,
        ],
    ) -> None:
        self.operations = operations

    def run(
        self, request: RunRequest[SettingsT, ReproductionInfoT]
    ) -> RunResult[ModelT, ScoreT, OptimizationT, ReproductionT, ExportT]:
        """Run load, baseline, optimize-or-reproduce, then export in that order."""

        model = self.operations.load_model(request.settings)
        evaluation = self.operations.evaluate_baseline(request.settings, model)

        if request.mode == RunMode.EVALUATE_ONLY:
            return RunResult(
                model=model,
                evaluation=evaluation,
                optimization=None,
                reproduction=None,
                exports=(),
            )

        if request.reproduction_information is None:
            if self.operations.optimize is None:
                raise ValueError("Optimization operation is not configured")
            optimization = self.operations.optimize(request.settings, model, evaluation)
            reproduction = None
            if optimization is None:
                return RunResult(
                    model=model,
                    evaluation=evaluation,
                    optimization=None,
                    reproduction=None,
                    exports=(),
                )
            operation_result: (
                OptimizationResult[OptimizationT] | ReproductionResult[ReproductionT]
            ) = optimization
        else:
            if self.operations.reproduce is None:
                raise ValueError("Reproduction operation is not configured")
            optimization = None
            reproduction = self.operations.reproduce(
                request.settings,
                model,
                evaluation,
                request.reproduction_information,
            )
            operation_result = reproduction

        if self.operations.export is None:
            raise ValueError("Export operation is not configured")
        exports = self.operations.export(
            request.settings, model, evaluation, operation_result
        )
        return RunResult(
            model=model,
            evaluation=evaluation,
            optimization=optimization,
            reproduction=reproduction,
            exports=exports,
        )


def run_engine(
    request: RunRequest[SettingsT, ReproductionInfoT],
    operations: EngineOperations[
        SettingsT,
        ModelT,
        ScoreT,
        OptimizationT,
        ReproductionT,
        ExportT,
        ReproductionInfoT,
    ],
) -> RunResult[ModelT, ScoreT, OptimizationT, ReproductionT, ExportT]:
    """Convenience entry point for a single engine run."""

    return RunEngine(operations).run(request)


def evaluate(
    evaluator: EvaluatorPort[EvaluatorScoreT_co],
) -> EvaluationResult[EvaluatorScoreT_co]:
    """Collect current scores alongside the evaluator's existing baseline values."""

    return EvaluationResult(
        baseline_scores=tuple(evaluator.baseline_scores),
        scores=tuple(evaluator.get_scores()),
    )


@dataclass(frozen=True)
class LocalExportResult:
    """Details of a local model export completed by the shared CLI helper."""

    destination: str
    strategy: Any


def _validate_export_directory(directory: Path, adapter: bool) -> None:
    """Reject an export unless it contains a model config and usable weights."""

    config_name = "adapter_config.json" if adapter else "config.json"
    config_path = directory / config_name
    try:
        config = json.loads(config_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise RuntimeError(
            f"Export is incomplete: '{config_name}' is missing or invalid."
        ) from error
    if not isinstance(config, dict) or not config:
        raise RuntimeError(f"Export is incomplete: '{config_name}' is empty.")

    if adapter:
        weight_patterns = ("adapter_model*.safetensors", "adapter_model*.bin")
        index_patterns = ("adapter_model*.index.json",)
    else:
        weight_patterns = (
            "model.safetensors",
            "model-*.safetensors",
            "pytorch_model.bin",
            "pytorch_model-*.bin",
        )
        index_patterns = (
            "model.safetensors.index.json",
            "pytorch_model.bin.index.json",
        )

    weight_files = {
        file_path
        for pattern in weight_patterns
        for file_path in directory.glob(pattern)
    }
    index_files = {
        file_path for pattern in index_patterns for file_path in directory.glob(pattern)
    }

    if any(
        not file_path.is_file() or file_path.stat().st_size == 0
        for file_path in weight_files
    ):
        raise RuntimeError("Export is incomplete: a model weight file is empty.")

    for index_path in index_files:
        try:
            index = json.loads(index_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as error:
            raise RuntimeError(
                f"Export is incomplete: '{index_path.name}' is invalid."
            ) from error
        weight_map = index.get("weight_map") if isinstance(index, dict) else None
        if not isinstance(weight_map, dict) or not weight_map:
            raise RuntimeError(
                f"Export is incomplete: '{index_path.name}' has no weight map."
            )
        for shard_name in set(weight_map.values()):
            if not isinstance(shard_name, str) or Path(shard_name).name != shard_name:
                raise RuntimeError(
                    f"Export is incomplete: '{index_path.name}' has an invalid shard path."
                )
            shard_path = directory / shard_name
            if not shard_path.is_file() or shard_path.stat().st_size == 0:
                raise RuntimeError(
                    f"Export is incomplete: weight shard '{shard_name}' is missing or empty."
                )

    if not weight_files and not index_files:
        expected = "adapter_model weights" if adapter else "model weights"
        raise RuntimeError(f"Export is incomplete: no {expected} were written.")


def export_local_model(
    model: Any,
    destination: str,
    strategy: Any,
    max_shard_size: int | str,
    release_memory: Callable[[], None],
    adapter_strategy: Any,
) -> LocalExportResult:
    """Publish a complete local export atomically without replacing an existing path."""

    destination_path = Path(destination)
    if not destination_path.name:
        raise ValueError("An export destination must name a directory.")

    destination_path.parent.mkdir(parents=True, exist_ok=True)
    if os.path.lexists(destination_path):
        raise FileExistsError(
            f"Export destination '{destination}' already exists; it was preserved."
        )

    staging_path = Path(
        tempfile.mkdtemp(
            prefix=f".{destination_path.name}.tmp-",
            dir=destination_path.parent,
        )
    )
    try:
        if strategy == adapter_strategy:
            model.model.save_pretrained(
                str(staging_path),
                max_shard_size=max_shard_size,
            )
        else:
            merged_model = model.get_merged_model()
            merged_model.save_pretrained(
                str(staging_path),
                max_shard_size=max_shard_size,
            )
            del merged_model
            release_memory()
            model.tokenizer.save_pretrained(str(staging_path))
            if model.processor is not None:
                model.processor.save_pretrained(str(staging_path))

        _validate_export_directory(staging_path, adapter=strategy == adapter_strategy)
        try:
            os.rename(staging_path, destination_path)
        except OSError as error:
            if os.path.lexists(destination_path):
                raise FileExistsError(
                    f"Export destination '{destination}' already exists; it was preserved."
                ) from error
            raise
    finally:
        if staging_path.exists():
            shutil.rmtree(staging_path)

    return LocalExportResult(destination=destination, strategy=strategy)
