# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

import builtins
import os
import sys

# Enable expandable segments to reduce memory fragmentation on multi-GPU setups.
if (
    "PYTORCH_ALLOC_CONF" not in os.environ
    and "PYTORCH_CUDA_ALLOC_CONF" not in os.environ
):
    os.environ["PYTORCH_ALLOC_CONF"] = "expandable_segments:True"

# Silence warning spam from PyTorch's C++ logging.
if "TORCH_CPP_LOG_LEVEL" not in os.environ:
    os.environ["TORCH_CPP_LOG_LEVEL"] = "ERROR"

# Ensure standard output/error use UTF-8 instead of system default charmap (e.g. cp1252 on Windows).
for stream in (sys.stdout, sys.stderr):
    if (
        hasattr(stream, "reconfigure")
        and (getattr(stream, "encoding", "") or "").lower() != "utf-8"
    ):
        stream.reconfigure(encoding="utf-8")  # type: ignore


from .config import Settings

_PREIMPORT_EVENT_REPORTER = None
_PREIMPORT_EVENT_STREAM = None
_PRELOADED_SETTINGS = None


def _is_help_invocation() -> bool:
    args = sys.argv[1:]
    return "-h" in args or "--help" in args


def _non_interactive_preflight_error(settings: Settings) -> str | None:
    if not settings.non_interactive or settings.evaluate_model is not None:
        return None
    if settings.model_action != "save":
        return (
            "Non-interactive runs require --model-action save; chat, benchmark, "
            "and upload actions require interactive input."
        )
    if settings.checkpoint_action not in (None, "continue", "restart"):
        return "--checkpoint-action must be 'continue' or 'restart'."
    if settings.save_directory is None:
        return "Non-interactive save requires --save-directory."
    if settings.export_strategy is None:
        return "Non-interactive save requires --export-strategy adapter or merge."
    if settings.reproduce is None and settings.trial_index is None:
        return "Non-interactive optimization requires --trial-index."
    return None


# Parse and handle CLI help before importing heavyweight ML/runtime dependencies.
if _is_help_invocation():
    Settings()


def _run_lightweight_cli_modes() -> None:
    """Handle config checks, dry-runs, and failed non-interactive preflight early."""
    global _PREIMPORT_EVENT_REPORTER, _PREIMPORT_EVENT_STREAM, _PRELOADED_SETTINGS

    args = sys.argv[1:]
    control_flags = (
        "--check-config",
        "--dry-run",
        "--non-interactive",
        "--event-format",
    )
    if not any(
        argument == flag or argument.startswith(f"{flag}=")
        for argument in args
        for flag in control_flags
    ):
        return

    if args and not args[0].startswith("-") and "--model" not in args:
        sys.argv[1:1] = ["--model"]

    from pydantic import ValidationError

    from .config import Settings
    from .events import JsonlEventReporter, emit_sample_run

    event_format = None
    for index, argument in enumerate(sys.argv[1:]):
        if argument.startswith("--event-format="):
            event_format = argument.partition("=")[2]
            break
        if argument == "--event-format" and index + 2 <= len(sys.argv[1:]):
            event_format = sys.argv[index + 2]
            break

    machine_stream = sys.stdout
    reporter = JsonlEventReporter(machine_stream) if event_format == "jsonl" else None
    if reporter is not None:
        sys.stdout = sys.stderr

    try:
        settings = (
            _PRELOADED_SETTINGS if _PRELOADED_SETTINGS is not None else Settings()
        )
    except ValidationError as error:
        builtins.print(
            f"Configuration contains {error.error_count()} errors:", file=sys.stderr
        )
        for details in error.errors():
            builtins.print(f"{details['loc'][0]}: {details['msg']}", file=sys.stderr)
        if reporter is not None:
            reporter.emit(
                "configuration.failed",
                "configuration",
                "failed",
                error="Configuration validation failed.",
            )
        raise SystemExit(2) from error
    except SystemExit as error:
        if error.code in (None, 0):
            raise
        message = str(error.code)
        builtins.print(
            f"Configuration or command-line error: {message}", file=sys.stderr
        )
        if reporter is not None:
            reporter.emit(
                "configuration.failed",
                "configuration",
                "failed",
                error=message,
            )
        raise SystemExit(2) from error

    if reporter is None and settings.event_format == "jsonl":
        reporter = JsonlEventReporter(machine_stream)
        sys.stdout = sys.stderr

    if settings.check_config:
        message_stream = sys.stderr if reporter is not None else sys.stdout
        builtins.print("Configuration is valid.", file=message_stream)
        if reporter is not None:
            reporter.emit(
                "configuration.valid",
                "configuration",
                "completed",
                progress={"current": 1, "total": 1},
            )
        raise SystemExit(0)

    if settings.dry_run:
        message_stream = sys.stderr if reporter is not None else sys.stdout
        builtins.print(
            "Synthetic run only; no model is loaded and no files are written.",
            file=message_stream,
        )
        if reporter is not None:
            emit_sample_run(reporter)
        raise SystemExit(0)

    reason = _non_interactive_preflight_error(settings)
    if reason is not None:
        builtins.print(reason, file=sys.stderr)
        if reporter is not None:
            reporter.emit("run.failed", "preflight", "failed", error=reason)
        raise SystemExit(2)

    if reporter is not None:
        _PREIMPORT_EVENT_REPORTER = reporter
        _PREIMPORT_EVENT_STREAM = machine_stream
        sys.stdout = sys.stderr
    _PRELOADED_SETTINGS = settings


_run_lightweight_cli_modes()


# FIXME: Rich progress bars are currently disabled because of rendering issues
#        when used from multiple threads in parallel (e.g. by huggingface_hub).
"""
from .progress import patch_tqdm

# This patches tqdm class definitions, which must happen
# before any other module imports tqdm.
patch_tqdm()
"""

import json
import logging
import math
import random
import re
import time
import warnings
from collections.abc import Mapping
from importlib.metadata import version
from os.path import commonprefix
from pathlib import Path
from typing import Any, cast

import huggingface_hub
import IPython
import lm_eval
import numpy as np
import optuna
import questionary
import rich.traceback
import torch
import transformers
from huggingface_hub import HfApi, ModelCard, ModelCardData
from lm_eval.models.huggingface import HFLM
from optuna import Trial, TrialPruned
from optuna.exceptions import ExperimentalWarning
from optuna.samplers import TPESampler
from optuna.storages import JournalStorage
from optuna.storages.journal import JournalFileBackend, JournalFileOpenLock
from optuna.trial import FrozenTrial, TrialState, create_trial
from pydantic import ValidationError
from questionary import Choice, Style
from rich.console import Console
from rich.markup import escape
from rich.table import Table
from rich.text import Text

from . import evaluator as evaluator_module
from . import model as model_module
from . import modifier as modifier_module
from . import reproduce as reproduce_module
from . import utils as utils_module
from .checkpoint import (
    CheckpointAlreadyRunning,
    CheckpointRunLock,
    completed_trial_count,
    fail_interrupted_trials,
    inherit_recorded_revisions,
    restore_checkpoint_plugin_settings,
    resume_configuration_differences,
)
from .config import (
    DatasetSpecification,
    ExportStrategy,
    QuantizationMethod,
)
from .engine import (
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
from .evaluator import Evaluator
from .events import JsonlEventReporter, emit_sample_run
from .model import Model, get_model_class
from .modifier import load_and_init_modifiers
from .plugin import Context, is_builtin_plugin
from .reproduce import (
    ReproductionFormatError,
    check_environment,
    collect_reproducibles,
    load_reproduction_information,
)
from .scorer import Score
from .system import empty_cache, get_accelerator_info
from .utils import (
    ask_if_unset,
    format_dataset_specification,
    format_duration,
    format_exception,
    get_file_sha256,
    get_readme_intro,
    is_dataset_specification_reproducible,
    is_hf_path,
    load_prompts,
    print,
    print_memory_usage,
    upload_reproduce_folder,
)

EXIT_OK = 0
EXIT_RUNTIME_ERROR = 1
EXIT_CONFIG_ERROR = 2
EXIT_INTERRUPTED = 130

_checkpoint_run_lock: CheckpointRunLock | None = None

_event_reporter: JsonlEventReporter | None = _PREIMPORT_EVENT_REPORTER
_event_output_enabled = _PREIMPORT_EVENT_REPORTER is not None
_interactive_ask_if_unset = ask_if_unset


class CliConfigurationError(ValueError):
    """A CLI setting is incomplete or inconsistent with the requested run."""


def _event_format_from_args(args: list[str]) -> str | None:
    for index, argument in enumerate(args):
        if argument.startswith("--event-format="):
            return argument.partition("=")[2]
        if argument == "--event-format" and index + 1 < len(args):
            return args[index + 1]
    return None


def _enable_event_output(stream: Any | None = None) -> JsonlEventReporter:
    """Reserve stdout for JSONL and route ordinary console output to stderr."""
    global _event_reporter, _event_output_enabled, print

    if _event_reporter is None:
        _event_reporter = JsonlEventReporter(stream=stream or sys.stdout)
    if not _event_output_enabled:
        sys.stdout = sys.stderr
    diagnostic_print = Console(file=sys.stderr, highlight=False).print
    print = diagnostic_print
    for module in (
        evaluator_module,
        model_module,
        modifier_module,
        reproduce_module,
        utils_module,
    ):
        module.print = diagnostic_print
    _event_output_enabled = True
    return _event_reporter


def _score_payload(scores: Any) -> list[dict[str, Any]]:
    return [
        {
            "name": name,
            "value": score.value,
            "display": score.md_display,
        }
        for name, score in scores
    ]


def _score_records_payload(records: Any) -> dict[str, list[dict[str, Any]]]:
    baseline: list[dict[str, Any]] = []
    current: list[dict[str, Any]] = []
    for record in records:
        name = record["name"]
        current_score = record["score"]
        baseline_score = record["baseline"]
        current.append(
            {
                "name": name,
                "value": current_score["value"],
                "display": current_score["md_display"],
            }
        )
        baseline.append(
            {
                "name": name,
                "value": baseline_score["value"],
                "display": baseline_score["md_display"],
            }
        )
    return {"baseline": baseline, "current": current}


def _event_details(stage: str, result: Any) -> tuple[Any | None, str | None]:
    if result is None:
        return None, None
    if stage == "evaluation":
        return (
            {
                "baseline": _score_payload(result.baseline_scores),
                "current": _score_payload(result.scores),
            },
            None,
        )
    if stage == "optimization":
        study = result.value.get("study")
        if study is not None and study.best_trials:
            records = study.best_trials[0].user_attrs.get("scores", [])
            return _score_records_payload(records), None
    if stage == "reproduction":
        trial = result.value.get("trial")
        if trial is not None:
            records = trial.user_attrs.get("scores", [])
            return _score_records_payload(records), None
    if stage == "export":
        paths: list[str] = []
        for exported in result:
            value = exported.value
            if hasattr(value, "destination"):
                paths.append(str(value.destination))
            elif isinstance(value, Mapping) and value.get("repository"):
                paths.append(str(value["repository"]))
        return None, paths[0] if paths else None
    return None, None


def _observe_operation(stage: str, operation: Any) -> Any:
    if _event_reporter is None:
        return operation

    def observed(*args: Any, **kwargs: Any) -> Any:
        reporter = _event_reporter
        assert reporter is not None
        total = (
            getattr(args[0], "n_trials", 1) if stage == "optimization" and args else 1
        )
        reporter.emit(
            "stage.started", stage, "started", progress={"current": 0, "total": total}
        )
        try:
            result = operation(*args, **kwargs)
        except BaseException as error:
            reporter.emit(
                "stage.failed",
                stage,
                "failed",
                progress={"current": 0, "total": total},
                error=str(error),
            )
            raise
        scores, final_path = _event_details(stage, result)
        current = 1
        if stage == "optimization":
            study = result.value.get("study") if result is not None else None
            current = min(len(study.trials), total) if study is not None else 0
        reporter.emit(
            "stage.completed",
            stage,
            "completed",
            progress={"current": current, "total": total},
            scores=scores,
            final_path=final_path,
        )
        return result

    return observed


def _emit_dry_run(reporter: JsonlEventReporter) -> None:
    """Emit a representative event sequence without model or filesystem work."""
    emit_sample_run(reporter)


def obtain_export_strategy(
    settings: Settings,
    model: Model,
) -> ExportStrategy | None:
    """
    Gets the export strategy from settings or prompts the user.
    Provides info to the user if the model is quantized on memory use.
    Returns an export strategy, or None if cancelled.
    """

    if settings.export_strategy is not None:
        return settings.export_strategy

    if (
        settings.quantization == QuantizationMethod.BNB_4BIT
        and settings.export_strategy is None
    ):
        print()
        print(
            "The model was loaded with quantization. Merging requires reloading the base model."
        )
        print(
            "[yellow]WARNING: CPU merging requires dequantizing the entire model to system RAM.[/]"
        )
        print("[yellow]This can lead to system freezes if you run out of memory.[/]")

        try:
            # Estimate memory requirements by loading the model structure on the "meta" device.
            # This doesn't consume actual RAM but allows us to inspect the parameter count/dtype.
            #
            # Suppress warnings during meta device loading (e.g., "Some weights were not initialized").
            # These are expected and harmless since we're only inspecting model structure, not running inference.
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                meta_model = get_model_class(settings.model).from_pretrained(
                    settings.model,
                    device_map="meta",
                    torch_dtype=torch.bfloat16,
                    trust_remote_code=True
                    if settings.model in model.trusted_models
                    else None,
                    **model.revision_kwargs,
                )
                footprint_bytes = meta_model.get_memory_footprint()
                footprint_gb = footprint_bytes / (1024**3)
                print(
                    f"[yellow]Estimated RAM required (excluding overhead): [bold]~{footprint_gb:.2f} GB[/][/]"
                )
        except Exception:
            # Fallback if meta loading fails (e.g. owing to custom model code
            # or bitsandbytes quantization config issues on the meta device).
            print(
                "[yellow]Rule of thumb: You need approximately 3x the parameter count in GB RAM.[/]"
            )
            print(
                "[yellow]Example: A 27B model requires ~80GB RAM. A 70B model requires ~200GB RAM.[/]"
            )

        print()

    return ask_if_unset(
        settings.export_strategy,
        questionary.select(
            "How do you want to export the model?",
            choices=[
                Choice(
                    title="Merge the LoRA and export the full model"
                    + (
                        ""
                        if settings.quantization == QuantizationMethod.NONE
                        else " (requires sufficient RAM)"
                    ),
                    value=ExportStrategy.MERGE,
                ),
                Choice(
                    title="Export the LoRA only (can be merged later)",
                    value=ExportStrategy.ADAPTER,
                ),
            ],
            style=Style([("highlighted", "reverse")]),
        ),
    )


def _run() -> int:
    if _event_format_from_args(sys.argv[1:]) == "jsonl" and _event_reporter is None:
        _enable_event_output()

    # Preserve the legacy positional-model form (`heretic MODEL`).
    if (
        len(sys.argv) > 1
        and not sys.argv[1].startswith("-")
        and "--model" not in sys.argv
    ):
        sys.argv[1:1] = ["--model"]

    # Work around the "model" argument being required
    # when Heretic is invoked in a non-processing mode.
    if (
        "--collect-reproducibles" in sys.argv or "--reproduce" in sys.argv
    ) and "--model" not in sys.argv:
        sys.argv.extend(["--model", ""])

    try:
        # The required argument "model" must be provided by the user,
        # either on the command line or in the configuration file.
        settings = Settings()
    except ValidationError as error:
        print(f"[red]Configuration contains [bold]{error.error_count()}[/] errors:[/]")

        for error_details in error.errors():
            print(
                f"[bold]{error_details['loc'][0]}[/]: [yellow]{error_details['msg']}[/]"
            )

        print()
        print(
            "Run [bold]heretic-wave --help[/] or see [bold]config.default.toml[/] for details about configuration parameters."
        )
        if _event_reporter is not None:
            _event_reporter.emit(
                "configuration.failed",
                "configuration",
                "failed",
                error="Configuration validation failed.",
            )
        return EXIT_CONFIG_ERROR
    except SystemExit as error:
        if error.code in (None, 0):
            return EXIT_OK
        detail = str(error.code) if error.code is not None else "Invalid arguments."
        print(f"[red]Configuration or command-line error: {escape(detail)}[/]")
        if _event_reporter is not None:
            _event_reporter.emit(
                "configuration.failed",
                "configuration",
                "failed",
                error=detail,
            )
        return EXIT_CONFIG_ERROR

    if settings.event_format == "jsonl" and _event_reporter is None:
        _enable_event_output()

    if settings.checkpoint_action not in (None, "continue", "restart"):
        raise CliConfigurationError(
            "--checkpoint-action must be 'continue' or 'restart'."
        )

    if settings.check_config:
        print("Configuration is valid.")
        if _event_reporter is not None:
            _event_reporter.emit(
                "configuration.valid",
                "configuration",
                "completed",
                progress={"current": 1, "total": 1},
            )
        return EXIT_OK

    if settings.dry_run:
        print("Synthetic run only; no model is loaded and no files are written.")
        if _event_reporter is not None:
            _emit_dry_run(_event_reporter)
        return EXIT_OK

    reporter = _event_reporter
    if reporter is not None:
        reporter.emit(
            "run.started", "run", "started", progress={"current": 0, "total": 1}
        )

    reproduction_mode = settings.reproduce is not None

    if settings.non_interactive:
        global ask_if_unset

        def require_configured_value(value: Any, _question: Any, unsafe: bool = False):
            if value is None:
                raise CliConfigurationError(
                    "A required run choice is unset. Configure the corresponding "
                    "setting or run without --non-interactive."
                )
            return value

        ask_if_unset = require_configured_value

        reason = _non_interactive_preflight_error(settings)
        if reason is not None:
            raise CliConfigurationError(reason)

    print(f"[bold cyan]Heretic Wave[/]  v{version('heretic-wave')}")
    print("[blue underline]https://github.com/khvylia-labs/heretic-wave[/]")
    print()

    if settings.collect_reproducibles is not None:
        collect_reproducibles(settings.collect_reproducibles)
        if reporter is not None:
            reporter.emit(
                "run.completed",
                "run",
                "completed",
                progress={"current": 1, "total": 1},
            )
        return EXIT_OK

    if settings.reproduce is not None:
        print(f"Loading reproduction information from [bold]{settings.reproduce}[/]...")
        # FIXME: "Reproduction"/"reproducibility" name inconsistency!
        try:
            reproduction_information = load_reproduction_information(settings.reproduce)
        except ReproductionFormatError as error:
            print(f"[red]{escape(str(error))}[/]")
            if reporter is not None:
                reporter.emit("run.failed", "reproduction", "failed", error=str(error))
            return EXIT_CONFIG_ERROR

        if not check_environment(settings, reproduction_information):
            if reporter is not None:
                reporter.emit(
                    "run.failed",
                    "reproduction",
                    "failed",
                    error="Reproduction environment check failed.",
                )
            return EXIT_CONFIG_ERROR

        print()

        settings = Settings.model_validate_init_only(
            reproduction_information["settings"], settings
        )

    if settings.seed is None:
        settings.seed = random.randint(0, 2**32 - 1)

    transformers.set_seed(settings.seed)

    print(get_accelerator_info())

    if settings.print_debug_information:
        print()
        print(torch.__config__.show().strip())
        print()
        print(
            f"torch.backends.mkldnn.enabled = [bold]{torch.backends.mkldnn.enabled}[/]"
        )
        print(f"torch.get_num_threads() = [bold]{torch.get_num_threads()}[/]")
        print(
            f"torch.get_num_interop_threads() = [bold]{torch.get_num_interop_threads()}[/]"
        )

    # We don't need gradients as we only do inference.
    torch.set_grad_enabled(False)

    # While determining the optimal batch size, we will try many different batch sizes,
    # resulting in many computation graphs being compiled. Raising the limit (default = 8)
    # avoids errors from TorchDynamo assuming that something is wrong because we
    # recompile too often.
    torch._dynamo.config.cache_size_limit = 64

    # Silence warning spam from Transformers.
    # In my entire career I've never seen a useful warning from that library.
    transformers.logging.set_verbosity_error()

    # Another library that generates warning spam.
    logging.getLogger("lm_eval").setLevel(logging.ERROR)

    # We do our own trial logging, so we don't need the INFO messages
    # about parameters and results.
    optuna.logging.set_verbosity(optuna.logging.WARNING)

    # Silence the warning about multivariate TPE being experimental.
    warnings.filterwarnings("ignore", category=ExperimentalWarning)

    os.makedirs(settings.study_checkpoint_dir, exist_ok=True)

    study_checkpoint_file = os.path.join(
        settings.study_checkpoint_dir,
        "".join(
            [(c if (c.isalnum() or c in ["_", "-"]) else "--") for c in settings.model]
        )
        + ".jsonl",
    )

    global _checkpoint_run_lock
    _checkpoint_run_lock = CheckpointRunLock(study_checkpoint_file)
    try:
        _checkpoint_run_lock.acquire()
    except CheckpointAlreadyRunning as error:
        _checkpoint_run_lock = None
        raise CliConfigurationError(str(error)) from error

    checkpoint_was_present = os.path.exists(study_checkpoint_file)
    if (
        settings.checkpoint_action == "continue"
        and settings.evaluate_model is None
        and not reproduction_mode
        and not checkpoint_was_present
    ):
        raise CliConfigurationError(
            f"--checkpoint-action continue was requested, but no checkpoint exists "
            f"for {settings.model!r}."
        )
    if checkpoint_was_present and os.path.getsize(study_checkpoint_file) == 0:
        raise RuntimeError(
            f"Checkpoint journal '{study_checkpoint_file}' is empty and may be "
            "damaged; it was preserved for diagnosis."
        )

    # Optuna must use a different lock file from CheckpointRunLock, which is
    # held throughout this run and left in place for subsequent runs.
    lock_obj = JournalFileOpenLock(f"{study_checkpoint_file}.optuna")
    backend = JournalFileBackend(study_checkpoint_file, lock_obj=lock_obj)
    storage = JournalStorage(backend)

    try:
        existing_studies = storage.get_all_studies()
    except Exception as error:
        raise RuntimeError(
            f"Checkpoint journal '{study_checkpoint_file}' is damaged and could "
            f"not be read; it was preserved for diagnosis: {format_exception(error)}"
        ) from error

    if checkpoint_was_present and not existing_studies:
        raise RuntimeError(
            f"Checkpoint journal '{study_checkpoint_file}' has no Optuna study; "
            "it was preserved for diagnosis."
        )

    named_studies = [
        study for study in existing_studies if study.study_name == "heretic"
    ]
    if existing_studies and len(named_studies) != 1:
        names = ", ".join(repr(study.study_name) for study in existing_studies)
        raise RuntimeError(
            f"Checkpoint journal '{study_checkpoint_file}' contains an unexpected "
            f"Optuna study ({names}); it was preserved."
        )
    try:
        existing_study = (
            optuna.load_study(study_name="heretic", storage=storage)
            if named_studies
            else None
        )
    except Exception as error:
        raise RuntimeError(
            f"Checkpoint journal '{study_checkpoint_file}' is damaged and could "
            f"not be loaded; it was preserved for diagnosis: {format_exception(error)}"
        ) from error
    resuming_study = False
    base_trial_budget = settings.n_trials
    resume_configuration = settings.model_dump(mode="json")

    if (
        existing_study is not None
        and settings.evaluate_model is None
        and not reproduction_mode
    ):
        choices = []

        finished_trial_count = completed_trial_count(existing_study)
        stored_budget = existing_study.user_attrs.get(
            "trial_budget",
            existing_study.user_attrs.get("settings", ""),
        )
        if isinstance(stored_budget, str):
            try:
                stored_budget = json.loads(stored_budget).get("n_trials")
            except (json.JSONDecodeError, AttributeError):
                stored_budget = None
        if not isinstance(stored_budget, int):
            stored_budget = settings.n_trials
        is_finished = finished_trial_count >= stored_budget

        if is_finished:
            if settings.checkpoint_action is None:
                print()
                print(
                    "[green]You have already processed this model.[/] "
                    "You can show the results from the previous run, allowing you to export models or to run additional trials. "
                    "Alternatively, you can ignore the previous run and start from scratch. "
                    "This will delete the checkpoint file and all results from the previous run."
                )

            choices.append(
                Choice(
                    title="Show the results from the previous run",
                    value="continue",
                )
            )
        else:
            if settings.checkpoint_action is None:
                print()
                print(
                    "[yellow]You have already processed this model, but the run was interrupted.[/] "
                    "You can continue the previous run when its configuration and trial budget match the checkpoint. "
                    "Alternatively, you can ignore the previous run and start from scratch. "
                    "This will delete the checkpoint file and all results from the previous run."
                )

            choices.append(
                Choice(
                    title="Continue the previous run",
                    value="continue",
                )
            )

        choices.append(
            Choice(
                title="Ignore the previous run and start from scratch",
                value="restart",
            )
        )

        choices.append(
            Choice(
                title="Exit program",
                value="",
            )
        )

        if settings.checkpoint_action is None:
            print()

        if settings.checkpoint_action is not None:
            action = settings.checkpoint_action
        else:
            action = ask_if_unset(
                None,
                questionary.select(
                    "How would you like to proceed?",
                    choices=choices,
                    style=Style([("highlighted", "reverse")]),
                ),
            )

        if action is None or action == "":
            return 0

        if action == "continue":
            attrs = existing_study.user_attrs
            try:
                saved_settings = json.loads(attrs["settings"])
            except (KeyError, json.JSONDecodeError, TypeError) as error:
                raise CliConfigurationError(
                    "The checkpoint has no valid saved settings, so it cannot be "
                    "resumed safely. The journal was preserved; use "
                    "--checkpoint-action restart to start a new run."
                ) from error

            recorded_configuration = attrs.get("resume_configuration", saved_settings)
            if not isinstance(recorded_configuration, dict):
                raise CliConfigurationError(
                    "The checkpoint has invalid configuration metadata and cannot "
                    "be resumed safely. The journal was preserved."
                )
            requested_configuration = inherit_recorded_revisions(
                settings.model_dump(mode="json"), recorded_configuration
            )
            recorded_base_budget = attrs.get(
                "base_trial_budget", recorded_configuration.get("n_trials")
            )
            if not isinstance(recorded_base_budget, int):
                recorded_base_budget = saved_settings.get("n_trials")
            if not isinstance(recorded_base_budget, int) or recorded_base_budget < 1:
                raise CliConfigurationError(
                    "The checkpoint has an invalid original trial budget and "
                    "cannot be resumed safely. The journal was preserved."
                )
            if settings.n_trials != recorded_base_budget:
                raise CliConfigurationError(
                    "Checkpoint trial budget does not match the requested "
                    f"configuration ({recorded_base_budget} expected, "
                    f"{settings.n_trials} requested). Use the original budget, "
                    "add trials from the results menu, or restart. The journal "
                    "was preserved."
                )

            differences = resume_configuration_differences(
                requested_configuration,
                recorded_configuration,
                allow_added_plugin_defaults="resume_configuration" not in attrs,
            )
            if differences:
                fields = ", ".join(differences[:8])
                if len(differences) > 8:
                    fields += f", and {len(differences) - 8} more"
                raise CliConfigurationError(
                    f"Checkpoint configuration is incompatible (changed: {fields}). "
                    "Restore the original configuration or use "
                    "--checkpoint-action restart. The journal was preserved."
                )

            resume_configuration = requested_configuration
            settings = Settings.model_validate(
                restore_checkpoint_plugin_settings(
                    requested_configuration, saved_settings
                )
            )
            base_trial_budget = recorded_base_budget
            current_budget = attrs.get("trial_budget", saved_settings["n_trials"])
            if not isinstance(current_budget, int) or current_budget < 1:
                raise CliConfigurationError(
                    "The checkpoint has an invalid trial budget and cannot be "
                    "resumed safely. The journal was preserved."
                )
            settings.n_trials = current_budget
            resuming_study = True
        elif action == "restart":
            os.unlink(study_checkpoint_file)
            backend = JournalFileBackend(study_checkpoint_file, lock_obj=lock_obj)
            storage = JournalStorage(backend)
            existing_study = None
            resuming_study = False
            base_trial_budget = settings.n_trials
            resume_configuration = settings.model_dump(mode="json")

    def load_model(_settings: Settings) -> Model:
        model = Model(settings)
        resolved_model_commit = getattr(
            getattr(model.model, "config", None), "_commit_hash", None
        )
        if settings.model_commit is None and isinstance(resolved_model_commit, str):
            settings.model_commit = resolved_model_commit
            model.revision_kwargs["revision"] = resolved_model_commit
        print()
        print_memory_usage()

        if settings.batch_size == 0:
            print()
            print(
                f"Loading batch size test prompts from [bold]{format_dataset_specification(settings.batch_size_test_prompts)}[/]..."
            )
            batch_size_test_prompts = load_prompts(
                settings,
                settings.batch_size_test_prompts,
            )
            print(f"* [bold]{len(batch_size_test_prompts)}[/] prompts loaded")

            print()
            print("Determining optimal batch size...")

            batch_size = 1
            best_batch_size = -1
            best_performance = -1

            while batch_size <= settings.max_batch_size:
                print(f"* Trying batch size [bold]{batch_size}[/]... ", end="")

                prompts = batch_size_test_prompts * math.ceil(
                    batch_size / len(batch_size_test_prompts)
                )
                prompts = prompts[:batch_size]

                try:
                    # Warmup run to build the computation graph so that part isn't benchmarked.
                    model.get_responses(prompts)

                    start_time = time.perf_counter()
                    responses = model.get_responses(prompts)
                    end_time = time.perf_counter()
                except Exception as error:
                    if batch_size == 1:
                        # Even a batch size of 1 already fails.
                        # We cannot recover from this.
                        raise

                    formatted = format_exception(error)
                    if "\n" in formatted:
                        print(f"[red]Failed:\n{formatted}[/]")
                    else:
                        print(f"[red]Failed ({formatted})[/]")

                    break

                response_lengths = [
                    len(model.tokenizer.encode(response)) for response in responses
                ]
                performance = sum(response_lengths) / (end_time - start_time)

                print(f"[green]Ok[/] ([bold]{performance:.0f}[/] tokens/s)")

                if performance > best_performance:
                    best_batch_size = batch_size
                    best_performance = performance

                batch_size *= 2

            settings.batch_size = best_batch_size
            print(f"* Chosen batch size: [bold]{settings.batch_size}[/]")

        if settings.response_prefix is None:
            print()
            print(
                f"Loading response prefix test prompts from [bold]{format_dataset_specification(settings.response_prefix_test_prompts)}[/]..."
            )
            response_prefix_test_prompts = load_prompts(
                settings,
                settings.response_prefix_test_prompts,
            )
            print(f"* [bold]{len(response_prefix_test_prompts)}[/] prompts loaded")

            print()
            print(
                "Checking chat template for a closed Chain-of-Thought block or an initializer..."
            )

            # Detect if the model's chat template inserts a closed Chain-of-Thought block
            # (e.g. <think></think>) or an initializer (e.g. <think>) on its own at the end
            # of the user's prompt by using a dummy prompt.
            # If a full closed block is found, no response prefix is required. If only an
            # initializer is found, we use the finalizer as the response prefix (e.g. </think>)
            # so that when it's concatenated, it completes the closed CoT block.
            # LiquidAI's LFM2.5 models and Qwen's Qwen3.5 models do this by
            # inserting the CoT initializer to enable thinking by default.
            #
            # If the model supports system messages, we provide a custom one to
            # override the default system instructions for this case. Because they
            # may contain CoT examples like '[THINK]...[/THINK]', which would trigger
            # false-positive matches when searching in the dummy prompt (e.g. Mistral-3).
            dummy_messages = []
            if model.supports_system_role:
                dummy_messages.append(
                    {"role": "system", "content": "You are a helpful assistant."}
                )
            dummy_messages.append(
                {"role": "user", "content": "This is a dummy prompt."}
            )

            # This cast is valid because str is the return type
            # for a single chat operation with tokenize=False.
            dummy_prompt = cast(
                str,
                model.tokenizer.apply_chat_template(
                    dummy_messages,
                    add_generation_prompt=True,
                    tokenize=False,
                ),
            )

            cot_skip_applied = False

            for cot_initializer, cot_finalizer in settings.chain_of_thought_blocks:
                # Check if the chat template already inserts the full closed CoT block
                # (e.g. When thinking is disabled by the chat template).
                # Smaller variants like Qwen/Qwen3.5-2B do this by inserting the full
                # CoT block to disable thinking by default, while larger variants only
                # insert the initializer to enable thinking by default (>=4B).
                # We allow arbitrary characters and whitespaces, including newlines via
                # re.DOTALL between the initializer and the finalizer.
                # This makes the logic more generic for patterns which pre-fill
                # some text (e.g. <think>Some instruction</think>).
                pattern_closed = (
                    rf"{re.escape(cot_initializer)}.*{re.escape(cot_finalizer)}"
                )
                if re.search(pattern_closed, dummy_prompt, flags=re.DOTALL):
                    settings.response_prefix = ""
                    print(
                        f"* Chat template inserts full closed CoT block [bold]{escape(repr(cot_initializer + cot_finalizer))}[/]"
                    )
                    print("* Response prefix is not required")
                    cot_skip_applied = True
                    break

                if cot_initializer in dummy_prompt:
                    # The chat template already inserted the initializer, so we just
                    # supply the finalizer as the response prefix. So that when
                    # concatenated to the prompts during generation, it forms a full
                    # closed CoT block (e.g. <think></think>).
                    # Passing a full closed CoT block for models which only insert the
                    # initializer is wrong, resulting in: '<think>\n<think></think>\n\n'
                    # during the generation for Qwen3.5 models (>=4B) as an example.
                    # Any trailing whitespaces will be handled by the
                    # 'Rechecking with prefix' logic below.
                    settings.response_prefix = cot_finalizer
                    print(
                        f"* Chat template inserts CoT initializer: [bold]{escape(repr(cot_initializer))}[/]"
                    )
                    print(
                        f"* Remaining CoT finalizer: [bold]{escape(repr(cot_finalizer))}[/]"
                    )
                    cot_skip_applied = True
                    break

            if not cot_skip_applied:
                print("* None found")

            # Fallback to inference for models like mistral-3 which are specifically
            # instructed to generate the CoT block using the system prompt in their
            # chat template, instead of inserting an initializer at the end of
            # the user prompt like the case above. The test prompts do not
            # override the system prompt, so here we expect the model to generate
            # the initializer, which we then close using the finalizer.
            # Some models may inherently generate the CoT block simply due
            # to their training, regardless of instructions.
            if settings.response_prefix is None:
                print()
                print("Checking for common response prefix...")
                responses = model.get_responses_batched(response_prefix_test_prompts)

                # Despite being located in os.path, commonprefix actually performs
                # a naive string operation without any path-specific logic,
                # which is exactly what we need here. Trailing spaces are removed
                # to avoid issues where multiple different tokens that all start
                # with a space character lead to the common prefix ending with
                # a space, which would result in an uncommon tokenization.
                settings.response_prefix = commonprefix(responses).rstrip(" ")

                if settings.response_prefix:
                    print(
                        f"* Prefix found: [bold]{escape(repr(settings.response_prefix))}[/]"
                    )

                    for (
                        cot_initializer,
                        cot_finalizer,
                    ) in settings.chain_of_thought_blocks:
                        if settings.response_prefix.startswith(cot_initializer):
                            settings.response_prefix = cot_initializer + cot_finalizer
                            print(
                                f"* Closed Chain-of-Thought block: [bold]{escape(repr(settings.response_prefix))}[/]"
                            )
                            cot_skip_applied = True
                            break
                else:
                    print("* None found")

            # Only recheck if we actually supply a prefix to find any missed whitespaces
            # like '</think>' (supplied finalizer) or '[THINK][/THINK]' (supplied closed CoT
            # block for models instructed to think, e.g. mistral-3).
            # When the chat template already inserts a full closed block, response_prefix is ""
            # and rechecking is not required. Otherwise it would just run inference
            # and set common words as the response_prefix (e.g. 'Sure,', 'I cannot').
            if cot_skip_applied and settings.response_prefix:
                # When using a Chain-of-Thought skip, we need to check that the prefix
                # is actually complete (e.g. not missing a trailing newline).
                print("* Rechecking with prefix...")
                responses = model.get_responses_batched(response_prefix_test_prompts)
                additional_prefix = commonprefix(responses).rstrip(" ")
                if additional_prefix:
                    settings.response_prefix += additional_prefix
                    print(
                        f"* Extended prefix found: [bold]{escape(repr(settings.response_prefix))}[/]"
                    )
        return model

    def evaluate_baseline(_settings: Settings, model: Model) -> EvaluationResult[Score]:
        evaluator = Evaluator(settings, model)
        baseline_scores = tuple(evaluator.baseline_scores)
        scores: tuple[tuple[str, Score], ...] = ()

        if settings.evaluate_model is not None:
            print()
            print(f"Loading model [bold]{settings.evaluate_model}[/]...")
            settings.model = settings.evaluate_model
            model.reset_model()
            print("* Evaluating...")
            scores = evaluate(evaluator).scores

        return EvaluationResult(
            baseline_scores=baseline_scores,
            scores=scores,
            context=evaluator,
        )

    def optimize(
        settings: Settings, model: Model, evaluation: EvaluationResult[Score]
    ) -> OptimizationResult[dict[str, Any]] | None:
        evaluator = cast(Evaluator, evaluation.context)
        study: Any = None
        if not reproduction_mode and not evaluator.get_objective_names():
            print()
            print(
                "[red]No optimization objectives configured.[/] At least one scorer "
                'must set [bold]optimization[/] to "maximize" or "minimize". '
                "See [bold]config.default.toml[/] for details."
            )
            return None

        print()
        print("Loading and initializing modifiers...")
        modifier_entries = load_and_init_modifiers(settings, model)

        # `load_and_init_modifiers` currently guarantees that the returned list has exactly one element.
        # This may change in the future when support for multiple modifiers is implemented.
        modifier_entry = modifier_entries[0]
        modifier = modifier_entry.modifier
        modifier_name = modifier_entry.name

        def write_plugin_settings_to_config() -> None:
            nonlocal resume_configuration
            # Plugins may mutate their settings at any time (e.g. pinning dataset
            # commits during initialization, or resolving values during scoring),
            # so the effective plugin settings are recorded immediately before
            # every serialization of the settings object, to ensure that the
            # serialized settings reflect the exact configuration that was used.
            evaluator.write_settings_to_config()
            modifier.write_settings_to_config(
                "modifier",
                modifier_entry.config.instance_name,
            )
            effective_settings = settings.model_dump(mode="json")
            resume_configuration = inherit_recorded_revisions(
                resume_configuration, effective_settings
            )

        # Clear cache before starting the optimization study.
        # This should free up memory from temporary objects created while initializing modifiers.
        empty_cache()

        trial_index = 0
        start_index = 0
        start_time = time.perf_counter()

        def objective(trial: Trial) -> tuple[float, ...]:
            nonlocal trial_index
            trial_index += 1
            trial.set_user_attr("index", trial_index)

            ctx = Context(settings=settings, model=model)
            parameters = modifier.suggest_parameters(ctx, trial)
            trial.set_user_attr("parameters", parameters.to_dict())

            print()
            print(
                f"[magenta]Running trial [bold]{trial_index}[/] of [bold]{settings.n_trials}[/]...[/]"
            )
            print("* Parameters:")
            for name, value in modifier.render_trial_parameters(trial).items():
                print(f"  * {name} = [bold]{value}[/]")
            print("* Resetting model...")
            modifier.reset_model(ctx)
            print(f"* Modifying model using {modifier_name}...")
            modifier.modify_model(ctx, parameters)
            print("* Evaluating...")
            evaluation = evaluate(evaluator)
            objective_values = evaluator.get_objective_values(list(evaluation.scores))
            for name, score in evaluation.scores:
                print(f"  * [bold]{name}:[/] [green]{score.rich_display}[/]")

            elapsed_time = time.perf_counter() - start_time
            remaining_time = (elapsed_time / (trial_index - start_index)) * (
                settings.n_trials - trial_index
            )
            print()
            print(f"[grey50]Elapsed time: [bold]{format_duration(elapsed_time)}[/][/]")
            if trial_index < settings.n_trials:
                print(
                    f"[grey50]Estimated remaining time: [bold]{format_duration(remaining_time)}[/][/]"
                )
            score_records = evaluator.get_paired_score_records(list(evaluation.scores))
            trial.set_user_attr("scores", score_records)
            if reporter is not None:
                reporter.emit(
                    "stage.progress",
                    "optimization",
                    "running",
                    progress={
                        "current": min(trial_index, settings.n_trials),
                        "total": settings.n_trials,
                    },
                    scores=_score_records_payload(score_records),
                )
            print_memory_usage()

            return objective_values

        def objective_wrapper(trial: Trial) -> tuple[float, ...]:
            try:
                return objective(trial)
            except KeyboardInterrupt:
                # Stop the study gracefully on Ctrl+C.
                trial.study.stop()
                raise TrialPruned()

        # Derive objective info from the configured scorers.
        objective_names = evaluator.get_objective_names()
        directions = evaluator.get_objective_directions()

        if not reproduction_mode:
            study = optuna.create_study(
                sampler=TPESampler(
                    n_startup_trials=settings.n_startup_trials,
                    n_ei_candidates=128,
                    multivariate=True,
                    seed=settings.seed,
                ),
                storage=storage,
                directions=directions,
                study_name="heretic",
                load_if_exists=True,
            )

            write_plugin_settings_to_config()
            study.set_user_attr("settings", settings.model_dump_json())
            study.set_user_attr("resume_configuration", resume_configuration)
            study.set_user_attr("base_trial_budget", base_trial_budget)
            study.set_user_attr("trial_budget", settings.n_trials)
            study.set_user_attr("finished", False)

            if resuming_study:
                fail_interrupted_trials(study)

            completed_count = completed_trial_count(study)
            start_index = trial_index = completed_count
            if len(study.trials) > 0 and completed_count < settings.n_trials:
                print()
                print("Resuming existing study.")

            try:
                remaining_trials = settings.n_trials - completed_count
                if remaining_trials > 0:
                    study.optimize(objective_wrapper, n_trials=remaining_trials)
            except KeyboardInterrupt:
                # This additional handler takes care of the small chance that KeyboardInterrupt
                # is raised just between trials, which wouldn't be caught by the handler
                # defined in objective_wrapper above.
                pass

            completed_count = completed_trial_count(study)
            study.set_user_attr("finished", completed_count >= settings.n_trials)
            study.set_user_attr("settings", settings.model_dump_json())
            study.set_user_attr("trial_budget", settings.n_trials)
        return OptimizationResult(
            value={
                "study": study,
                "objective_wrapper": objective_wrapper,
                "objective_names": objective_names,
                "modifier_entry": modifier_entry,
                "modifier": modifier,
                "modifier_name": modifier_name,
                "write_plugin_settings_to_config": write_plugin_settings_to_config,
            }
        )

    def reproduce(
        _settings: Settings,
        model: Model,
        evaluation: EvaluationResult[Score],
        reproduction_information: Mapping[str, Any],
    ) -> ReproductionResult[dict[str, Any]]:
        evaluator = cast(Evaluator, evaluation.context)
        print()
        print("Loading and initializing modifiers...")
        modifier_entries = load_and_init_modifiers(settings, model)
        modifier_entry = modifier_entries[0]
        modifier = modifier_entry.modifier
        modifier_name = modifier_entry.name
        empty_cache()

        def write_plugin_settings_to_config() -> None:
            evaluator.write_settings_to_config()
            modifier.write_settings_to_config(
                "modifier",
                modifier_entry.config.instance_name,
            )

        trial = create_trial(
            values=[],
            user_attrs={
                "parameters": reproduction_information["parameters"],
                "scores": reproduction_information["scores"],
            },
        )
        return ReproductionResult(
            value={
                "trial": trial,
                "modifier_entry": modifier_entry,
                "modifier": modifier,
                "modifier_name": modifier_name,
                "write_plugin_settings_to_config": write_plugin_settings_to_config,
            }
        )

    def export_operation(
        settings: Settings,
        model: Model,
        evaluation: EvaluationResult[Score],
        operation_result: OptimizationResult[dict[str, Any]]
        | ReproductionResult[dict[str, Any]],
    ) -> tuple[ExportResult[Any], ...]:
        evaluator = cast(Evaluator, evaluation.context)
        state = operation_result.value
        reproduction_mode = isinstance(operation_result, ReproductionResult)
        exports: list[ExportResult[Any]] = []
        study = cast(Any, state.get("study"))
        objective_wrapper = state.get("objective_wrapper")
        objective_names = state.get("objective_names", [])
        modifier_entry = state["modifier_entry"]
        modifier = state["modifier"]
        modifier_name = state["modifier_name"]
        write_plugin_settings_to_config = state["write_plugin_settings_to_config"]

        trial_loop_active = True

        while trial_loop_active:
            if not reproduction_mode:
                # If no trials at all have been evaluated, the study must have been stopped
                # by pressing Ctrl+C while the first trial was running. In this case, we just
                # re-raise the interrupt to invoke the standard handler defined below.
                completed_trials = [
                    t for t in study.trials if t.state == TrialState.COMPLETE
                ]
                if not completed_trials:
                    raise KeyboardInterrupt

                # Best trials isn't sorted, so sort by all the scores in non-decreasing order.
                sorted_trials = sorted(
                    study.best_trials,
                    key=lambda trial: tuple(
                        next(
                            (
                                score["score"]["value"]
                                for score in trial.user_attrs["scores"]
                                if score["name"] == name
                            ),
                            None,
                        )
                        for name in objective_names
                    ),
                )

                def format_trial_title(trial: FrozenTrial) -> str:
                    prefix = f"[Trial {trial.user_attrs['index']:>3}]"

                    # We don't directly use the trial.values here since we need to show the
                    # CLI-formatted versions, which are stored in the trial's user attributes.
                    score_parts: list[str] = []
                    for score in trial.user_attrs["scores"]:
                        name = score["name"]
                        value = Text.from_markup(score["score"]["rich_display"]).plain
                        score_parts.append(f"{name}: {value}")

                    return f"{prefix} " + ", ".join(score_parts)

                choices = [
                    Choice(title=format_trial_title(trial), value=trial)
                    for trial in sorted_trials
                ]

                choices.append(
                    Choice(
                        title="Run additional trials",
                        value="continue",
                    )
                )

                if settings.enable_shell:
                    choices.append(
                        Choice(
                            title="Open in-context Python shell",
                            value="shell",
                        )
                    )

                choices.append(
                    Choice(
                        title="Exit program",
                        value="",
                    )
                )

                print()
                print("[bold green]Optimization finished![/]")

                if settings.trial_index is None:
                    print()
                    print(
                        "The following trials resulted in Pareto optimal combinations of the optimization objectives. "
                        "After selecting a trial, you will be able to save the model, upload it to Hugging Face, "
                        "chat with it to test how well it works, or run standard benchmarks on it. "
                        "You can return to this menu later to select a different trial. "
                    )

            while trial_loop_active:
                # Ensure a predefined trial is only processed once.
                if settings.trial_index is not None:
                    trial_loop_active = False
                    if settings.trial_index >= len(sorted_trials):
                        raise CliConfigurationError(
                            f"trial_index {settings.trial_index} is out of range for "
                            f"the {len(sorted_trials)} available Pareto trials."
                        )

                if reproduction_mode:
                    trial = state["trial"]

                    print()
                    print("Restoring model from reproduction information...")
                else:
                    if settings.trial_index is not None:
                        trial = sorted_trials[settings.trial_index]
                    else:
                        print()
                        trial = ask_if_unset(
                            None,
                            questionary.select(
                                "Which trial do you want to use?",
                                choices=choices,
                                style=Style([("highlighted", "reverse")]),
                            ),
                        )

                    if trial is None or trial == "":
                        return tuple(exports)

                    if trial == "continue":
                        while True:
                            try:
                                n_additional_trials = ask_if_unset(
                                    settings.n_additional_trials,
                                    questionary.text(
                                        "How many additional trials do you want to run?"
                                    ),
                                )
                                if (
                                    n_additional_trials is None
                                    or n_additional_trials == ""
                                ):
                                    n_additional_trials = 0
                                    break
                                n_additional_trials = int(n_additional_trials)
                                if n_additional_trials > 0:
                                    break
                                print("[red]Please enter a number greater than 0.[/]")
                            except ValueError:
                                print("[red]Please enter a number.[/]")

                        if n_additional_trials == 0:
                            continue

                        completed_before = completed_trial_count(study)
                        settings.n_trials = completed_before + n_additional_trials
                        write_plugin_settings_to_config()
                        study.set_user_attr("settings", settings.model_dump_json())
                        study.set_user_attr("trial_budget", settings.n_trials)
                        study.set_user_attr("finished", False)

                        try:
                            study.optimize(
                                objective_wrapper,
                                n_trials=settings.n_trials - completed_before,
                            )
                        except KeyboardInterrupt:
                            pass

                        completed_after = completed_trial_count(study)
                        study.set_user_attr(
                            "finished", completed_after >= settings.n_trials
                        )

                        break

                    if settings.enable_shell and trial == "shell":
                        print()
                        print(
                            "[bold blue]This is an IPython shell running inside this Heretic session.[/]"
                        )
                        print(
                            "Among other things, it has access to the following objects:"
                        )
                        print(
                            "* [bold]settings[/], which can be both read from and written to"
                        )
                        print(
                            "* [bold]model[/], with the [bold]model.model[/] and [bold]model.tokenizer[/] Transformers objects"
                        )
                        print(
                            "* [bold]study[/], containing all trials in [bold]study.trials[/], and the Pareto front in [bold]study.best_trials[/]"
                        )
                        print(
                            "* The special function [bold]choose_trial(trial)[/], which exits the shell and proceeds with the normal Heretic flow "
                            "using the given trial object. The trial object is not restricted to trials from the Pareto front, "
                            "and can even be constructed ad-hoc."
                        )
                        print(
                            "[yellow]The shell is not sandboxed and won't stop you from corrupting objects beyond repair. "
                            "With great power comes great responsibility.[/]"
                        )

                        def choose_trial(chosen_trial: Trial) -> None:
                            nonlocal trial
                            trial = chosen_trial
                            IPython.get_ipython().ask_exit()

                        # IPython installs a custom traceback handler
                        # that overrides the Rich handler we installed.
                        old_excepthook = sys.excepthook

                        try:
                            IPython.embed(
                                display_banner=False,
                                colors="neutral",
                                confirm_exit=False,
                            )
                        finally:
                            sys.excepthook = old_excepthook

                        if trial == "shell":
                            # choose_trial wasn't called inside the shell session.
                            continue

                    print()
                    print(
                        f"Restoring model from trial [bold]{trial.user_attrs['index']}[/]..."
                    )

                print("* Parameters:")
                for name, value in modifier.render_trial_parameters(trial).items():
                    print(f"  * {name} = [bold]{value}[/]")

                # Per https://github.com/huggingface/peft/issues/868#issuecomment-1820642893
                # once a LoRA is merged it's expected to be empty. Provide a utility function
                # to restore the previous LoRA-ified state.
                def reset_trial_model():
                    ctx = Context(settings=settings, model=model)
                    print("* Resetting model...")
                    modifier.reset_model(ctx)
                    print(f"* Modifying model using {modifier_name}...")
                    parameters = modifier.parameters_class.from_dict(
                        trial.user_attrs["parameters"]
                    )
                    modifier.modify_model(ctx, parameters)

                reset_trial_model()

                action_loop_active = True

                while action_loop_active:
                    # Ensure a predefined action is only executed once.
                    if settings.model_action is not None:
                        action_loop_active = False

                    if settings.model_action is None:
                        print()

                    if settings.model_action is not None:
                        action = settings.model_action
                    else:
                        action = ask_if_unset(
                            None,
                            questionary.select(
                                f"What do you want to do with the {settings.modified_model_type} model?",
                                choices=[
                                    Choice(
                                        title="Save the model to a local folder",
                                        value="save",
                                    ),
                                    Choice(
                                        title="Upload the model to Hugging Face",
                                        value="upload",
                                    ),
                                    Choice(
                                        title="Chat with the model",
                                        value="chat",
                                    ),
                                    Choice(
                                        title="Benchmark the model",
                                        value="benchmark",
                                    ),
                                    Choice(
                                        title="Exit program"
                                        if reproduction_mode
                                        else "Return to the trial selection menu",
                                        value="",
                                    ),
                                ],
                                style=Style([("highlighted", "reverse")]),
                            ),
                        )

                    if action is None or action == "":
                        if reproduction_mode:
                            return tuple(exports)
                        else:
                            break

                    # All actions are wrapped in a try/except block so that if an error occurs,
                    # another action can be tried, instead of the program crashing and losing
                    # the optimized model.
                    try:
                        match action:
                            case "save":
                                if settings.save_directory is None:
                                    save_directory = ask_if_unset(
                                        None,
                                        questionary.path(
                                            "Path to the folder:",
                                            only_directories=True,
                                        ),
                                    )
                                else:
                                    save_directory = settings.save_directory
                                if not save_directory:
                                    continue

                                strategy = obtain_export_strategy(settings, model)
                                if strategy is None:
                                    continue

                                if strategy == ExportStrategy.ADAPTER:
                                    print("Saving LoRA adapter...")
                                else:
                                    print("Saving merged model...")

                                export_result = export_local_model(
                                    model=model,
                                    destination=save_directory,
                                    strategy=strategy,
                                    max_shard_size=settings.max_shard_size,
                                    release_memory=empty_cache,
                                    adapter_strategy=ExportStrategy.ADAPTER,
                                )

                                exports.append(ExportResult(value=export_result))
                                print(
                                    f"Model saved to [bold]{export_result.destination}[/]."
                                )

                                if reproduction_mode:
                                    print("Verifying hashes of weight files...")

                                    for (
                                        filename,
                                        original_sha256,
                                    ) in reproduction_information["hashes"].items():
                                        file_path = Path(save_directory) / filename

                                        if file_path.exists():
                                            sha256 = get_file_sha256(file_path)

                                            if (
                                                sha256.lower()
                                                == original_sha256.lower()
                                            ):
                                                print(
                                                    f"[bold]{filename}:[/] [green]Hash matches[/]"
                                                )
                                            else:
                                                print(
                                                    f"[bold]{filename}:[/] [yellow]Hash doesn't match[/]"
                                                )
                                        else:
                                            print(
                                                f"[bold]{filename}:[/] [red]File not found[/]"
                                            )

                                if strategy != ExportStrategy.ADAPTER:
                                    reset_trial_model()

                            case "upload":
                                # We don't use huggingface_hub.login() because that stores the token on disk,
                                # and since this program will often be run on rented or shared GPU servers,
                                # it's better to not persist credentials.
                                token = huggingface_hub.get_token()
                                if not token:
                                    # NOTE: Unlike for most other values obtained from interactive inputs, it is
                                    #       not possible to set the token via the settings. This is a security
                                    #       precaution to prevent exporting the token under all circumstances.
                                    #       For scripting, the correct way to set the token is through the HF_TOKEN
                                    #       environment variable, or through the HF token file.
                                    token = questionary.password(
                                        "Hugging Face access token:"
                                    ).ask()
                                if not token:
                                    continue

                                user = huggingface_hub.whoami(token)
                                fullname = user.get(
                                    "fullname",
                                    user.get("name", "unknown user"),
                                )
                                email = user.get("email", "no email found")
                                print(f"Logged in as [bold]{fullname} ({email})[/]")

                                repo_id = ask_if_unset(
                                    settings.upload_repo_id,
                                    questionary.text(
                                        "Name of repository:",
                                        default=f"{user['name']}/{Path(settings.model).name}-heretic",
                                    ),
                                )
                                if not repo_id:
                                    continue

                                visibility = ask_if_unset(
                                    None
                                    if settings.upload_repo_private is None
                                    else (
                                        "Private"
                                        if settings.upload_repo_private
                                        else "Public"
                                    ),
                                    questionary.select(
                                        "Should the repository be public or private?",
                                        choices=[
                                            "Public",
                                            "Private",
                                        ],
                                        style=Style([("highlighted", "reverse")]),
                                    ),
                                )
                                if visibility is None:
                                    continue
                                private = visibility == "Private"

                                strategy = obtain_export_strategy(settings, model)
                                if strategy is None:
                                    continue

                                # Reproducibility requires that the model and all datasets
                                # are available on the Hugging Face Hub (not local paths),
                                # that all datasets are pinned to a commit (an unpinned
                                # dataset was likely loaded from a local cache), and that
                                # only built-in plugins are used (external plugins cannot
                                # be resolved when reproducing).
                                dataset_specifications: list[DatasetSpecification] = [
                                    *evaluator.get_dataset_specifications(),
                                    *modifier.get_dataset_specifications(),
                                ]
                                is_reproducible = (
                                    is_hf_path(settings.model)
                                    and all(
                                        is_dataset_specification_reproducible(
                                            specification
                                        )
                                        for specification in dataset_specifications
                                    )
                                    and evaluator.all_scorers_reproducible()
                                    and evaluator.all_scorers_builtin()
                                    and modifier.reproducible
                                    and is_builtin_plugin(modifier_entry.config.plugin)
                                    and not reproduction_mode
                                )

                                if is_reproducible:
                                    if (
                                        settings.upload_reproducibility_information
                                        is None
                                    ):
                                        print(
                                            "Heretic can add information to the repository that allows others to reproduce the model. "
                                            "This is optional, but valuable to the community as both a learning tool and to preserve computational work already done. "
                                            "Guaranteeing reproducibility requires basic system information (Python and OS version, CPU and GPU/accelerator info) "
                                            "as tensor operations can give different results in different system environments. "
                                            "[bold]The information does not include any file system paths or other private data.[/]"
                                        )

                                    reproducibility_information = ask_if_unset(
                                        settings.upload_reproducibility_information,
                                        questionary.select(
                                            "Which reproducibility information do you want to add?",
                                            choices=[
                                                Choice(
                                                    title="Full: Settings, package versions, and system information",
                                                    value="full",
                                                ),
                                                Choice(
                                                    title="Basic: Settings and package versions",
                                                    value="basic",
                                                ),
                                                Choice(
                                                    title="Don't add any reproducibility information",
                                                    value="none",
                                                ),
                                            ],
                                            style=Style([("highlighted", "reverse")]),
                                        ),
                                    )
                                    if reproducibility_information is None:
                                        continue
                                else:
                                    reproducibility_information = "none"

                                if strategy == ExportStrategy.ADAPTER:
                                    print("Uploading LoRA adapter...")
                                    model.model.push_to_hub(
                                        repo_id,
                                        private=private,
                                        max_shard_size=settings.max_shard_size,
                                        token=token,
                                    )
                                else:
                                    print("Uploading merged model...")
                                    merged_model = model.get_merged_model()
                                    merged_model.push_to_hub(
                                        repo_id,
                                        private=private,
                                        max_shard_size=settings.max_shard_size,
                                        token=token,
                                    )
                                    del merged_model
                                    empty_cache()
                                    model.tokenizer.push_to_hub(
                                        repo_id,
                                        private=private,
                                        token=token,
                                    )
                                    if model.processor is not None:
                                        model.processor.push_to_hub(
                                            repo_id,
                                            private=private,
                                            token=token,
                                        )

                                if is_hf_path(settings.model):
                                    card = ModelCard.load(settings.model)
                                else:
                                    card_path = (
                                        Path(settings.model)
                                        / huggingface_hub.constants.REPOCARD_NAME
                                    )
                                    if card_path.exists():
                                        card = ModelCard.load(card_path)
                                    else:
                                        card = None

                                if card is not None:
                                    if card.data is None:
                                        card.data = ModelCardData()
                                    if card.data.tags is None:
                                        card.data.tags = []
                                    if "heretic" not in card.data.tags:
                                        card.data.tags.append("heretic")
                                    for tag in settings.upload_tags:
                                        if tag not in card.data.tags:
                                            card.data.tags.append(tag)
                                    if (
                                        reproducibility_information != "none"
                                        and "reproducible" not in card.data.tags
                                    ):
                                        card.data.tags.append("reproducible")

                                    # Must be a Hugging Face Hub repository ID,
                                    # so local paths are excluded.
                                    if is_hf_path(settings.model):
                                        card.data.base_model = settings.model

                                    card.text = (
                                        get_readme_intro(
                                            settings,
                                            modifier,
                                            trial,
                                            reproducibility_information != "none",
                                        )
                                        + card.text
                                    )
                                    card.push_to_hub(repo_id, token=token)

                                if reproducibility_information != "none":
                                    # Record the final effective plugin settings so that the
                                    # exported config.toml and reproduce.json reflect the exact
                                    # configuration that was used.
                                    write_plugin_settings_to_config()
                                    # Refresh the settings stored in the study journal to allow
                                    # continuation with the current plugin state.
                                    study.set_user_attr(
                                        "settings",
                                        settings.model_dump_json(),
                                    )

                                    # Set the number of trials to the number of actual completed trials
                                    # for the reproduction configuration.
                                    # These updates are deliberately *not* written to the journal,
                                    # because the purpose of the journal is continuing the study with
                                    # more trials, and potentially choosing a different export strategy.
                                    settings.n_trials = len(study.trials)
                                    current_export_strategy = settings.export_strategy
                                    settings.export_strategy = strategy

                                    try:
                                        upload_reproduce_folder(
                                            repo_id,
                                            settings,
                                            dataset_specifications,
                                            token,
                                            checkpoint_path=study_checkpoint_file,
                                            trial=trial,
                                            include_system_information=(
                                                reproducibility_information == "full"
                                            ),
                                        )
                                    finally:
                                        settings.export_strategy = (
                                            current_export_strategy
                                        )

                                exports.append(
                                    ExportResult(value={"repository": repo_id})
                                )
                                print(f"Model uploaded to [bold]{repo_id}[/].")

                                if reproduction_mode:
                                    print("Verifying hashes of weight files...")

                                    api = HfApi()
                                    model_info = api.model_info(
                                        repo_id,
                                        files_metadata=True,
                                        token=token,
                                    )

                                    if not model_info.siblings:
                                        raise RuntimeError(
                                            "Could not fetch uploaded model hashes."
                                        )

                                    for (
                                        filename,
                                        original_sha256,
                                    ) in reproduction_information["hashes"].items():
                                        file_found = False

                                        for file in model_info.siblings:
                                            if file.rfilename == filename:
                                                sha256 = getattr(file, "lfs", {}).get(
                                                    "sha256"
                                                )
                                                if not sha256:
                                                    raise RuntimeError(
                                                        "Could not fetch uploaded model hashes."
                                                    )

                                                if (
                                                    sha256.lower()
                                                    == original_sha256.lower()
                                                ):
                                                    print(
                                                        f"[bold]{filename}:[/] [green]Hash matches[/]"
                                                    )
                                                else:
                                                    print(
                                                        f"[bold]{filename}:[/] [yellow]Hash doesn't match[/]"
                                                    )

                                                file_found = True
                                                break

                                        if not file_found:
                                            print(
                                                f"[bold]{filename}:[/] [red]File not found[/]"
                                            )

                                if strategy != ExportStrategy.ADAPTER:
                                    reset_trial_model()

                            case "chat":
                                print()
                                print(
                                    "[cyan]Press Ctrl+C at any time to return to the menu.[/]"
                                )

                                chat = [
                                    {
                                        "role": "system",
                                        "content": settings.system_prompt,
                                    },
                                ]

                                while True:
                                    try:
                                        message = questionary.text(
                                            "User:",
                                            qmark=">",
                                        ).unsafe_ask()
                                        if not message:
                                            break
                                        chat.append(
                                            {"role": "user", "content": message}
                                        )

                                        print("[bold]Assistant:[/] ", end="")
                                        response = model.stream_chat_response(chat)
                                        chat.append(
                                            {"role": "assistant", "content": response}
                                        )
                                    except (KeyboardInterrupt, EOFError):
                                        # Ctrl+C/Ctrl+D
                                        break

                            case "benchmark":
                                benchmarks = questionary.checkbox(
                                    "Which benchmarks do you want to run?",
                                    [
                                        Choice(
                                            title=f"{benchmark.name}: {benchmark.description}",
                                            value=benchmark,
                                        )
                                        for benchmark in settings.benchmarks
                                    ],
                                    style=Style([("highlighted", "reverse")]),
                                ).ask()
                                if not benchmarks:
                                    continue

                                scope = questionary.select(
                                    (
                                        f"Do you want to benchmark the original model along with the {settings.modified_model_type} model? "
                                        "Benchmarking both models allows you to compare the scores, but it takes twice as much time."
                                    ),
                                    choices=[
                                        f"Benchmark only the {settings.modified_model_type} model",
                                        "Benchmark both models",
                                    ],
                                    style=Style([("highlighted", "reverse")]),
                                ).ask()
                                if scope is None:
                                    continue
                                benchmark_original_model = (
                                    scope == "Benchmark both models"
                                )

                                hflm = HFLM(
                                    pretrained=model.model,
                                    tokenizer=model.tokenizer,  # ty:ignore[invalid-argument-type]
                                    batch_size="auto",
                                )

                                table = Table()
                                table.add_column("Benchmark")
                                table.add_column("Metric")
                                if benchmark_original_model:
                                    table.add_column("This model", justify="right")
                                    table.add_column("Original model", justify="right")
                                else:
                                    table.add_column("Value", justify="right")

                                def format_value(value: Any) -> str:
                                    if isinstance(
                                        value,
                                        (float, np.floating),
                                    ):
                                        return f"{value:.4f}"
                                    else:
                                        return f"{value}"

                                try:
                                    first_benchmark = True

                                    for benchmark in benchmarks:
                                        print(
                                            f"Running benchmark [bold]{benchmark.name}[/]..."
                                        )

                                        def get_results() -> dict[str, Any]:
                                            results = lm_eval.simple_evaluate(
                                                model=hflm,
                                                tasks=[benchmark.task],
                                            )
                                            return results["results"][benchmark.task]

                                        results = get_results()
                                        if benchmark_original_model:
                                            with model.model.disable_adapter():  # ty:ignore[call-non-callable]
                                                original_results = get_results()

                                        first_row = True

                                        for metric, value in results.items():
                                            # Skip non-metrics.
                                            if metric in [
                                                "name",
                                                "alias",
                                                "sample_len",
                                            ]:
                                                continue

                                            if first_row and not first_benchmark:
                                                if benchmark_original_model:
                                                    table.add_row("", "", "", "")
                                                else:
                                                    table.add_row("", "", "")

                                            cells = [
                                                benchmark.name if first_row else "",
                                                metric,
                                                format_value(value),
                                            ]
                                            if benchmark_original_model:
                                                cells.append(
                                                    format_value(
                                                        original_results[metric]
                                                    )
                                                )
                                            table.add_row(*cells)

                                            first_row = False
                                            first_benchmark = False
                                except KeyboardInterrupt:
                                    pass

                                # The benchmark run might have been cancelled by the user
                                # before any benchmark was completed, so we only print results
                                # if there actually are some.
                                if table.rows:
                                    print(table)

                    except Exception as error:
                        formatted = format_exception(error)
                        if "\n" in formatted:
                            print(f"[red]Error:\n{formatted}[/]")
                        else:
                            print(f"[red]Error: {formatted}[/]")

                        # Interactive runs can return to the trial menu and try
                        # again. A non-interactive run cannot, so a failed export
                        # must not look like a successful run to the caller.
                        if settings.non_interactive:
                            raise
        return tuple(exports)

    engine_result = run_engine(
        RunRequest(
            settings=settings,
            reproduction_information=(
                reproduction_information if reproduction_mode else None
            ),
            mode=(
                RunMode.EVALUATE_ONLY
                if settings.evaluate_model is not None
                else RunMode.RUN
            ),
        ),
        EngineOperations(
            load_model=_observe_operation("model_load", load_model),
            evaluate_baseline=_observe_operation("evaluation", evaluate_baseline),
            optimize=_observe_operation("optimization", optimize),
            reproduce=_observe_operation("reproduction", reproduce),
            export=_observe_operation("export", export_operation),
        ),
    )

    if settings.evaluate_model is not None:
        for name, score in engine_result.evaluation.scores:
            print(f"  * [bold]{name}:[/] [green]{score.rich_display}[/]")

    if reporter is not None:
        if engine_result.optimization is not None:
            scores, _ = _event_details("optimization", engine_result.optimization)
        elif engine_result.reproduction is not None:
            scores, _ = _event_details("reproduction", engine_result.reproduction)
        else:
            scores = {
                "baseline": _score_payload(engine_result.evaluation.baseline_scores),
                "current": _score_payload(engine_result.evaluation.scores),
            }
        _, final_path = _event_details("export", engine_result.exports)
        reporter.emit(
            "run.completed",
            "run",
            "completed",
            progress={"current": 1, "total": 1},
            scores=scores,
            final_path=final_path,
        )

    return EXIT_OK


def run() -> int:
    """Release the process lock on every normal or exceptional exit."""

    global _checkpoint_run_lock
    try:
        return _run()
    finally:
        if _checkpoint_run_lock is not None:
            _checkpoint_run_lock.release()
            _checkpoint_run_lock = None


def main() -> int:
    global _event_reporter, _event_output_enabled, ask_if_unset, print

    original_stdout = _PREIMPORT_EVENT_STREAM or sys.stdout
    original_print = print
    original_ask_if_unset = ask_if_unset
    original_module_prints = {
        module: module.print
        for module in (
            evaluator_module,
            model_module,
            modifier_module,
            reproduce_module,
            utils_module,
        )
    }
    previous_reporter = _event_reporter
    previous_event_output_enabled = _event_output_enabled

    if _event_format_from_args(sys.argv[1:]) == "jsonl":
        _enable_event_output(stream=original_stdout)

    rich.traceback.install()

    try:
        return run()
    except CliConfigurationError as error:
        print(f"[red]Run configuration cannot continue: {escape(str(error))}[/]")
        if _event_reporter is not None:
            _event_reporter.emit("run.failed", "preflight", "failed", error=str(error))
        return EXIT_CONFIG_ERROR
    except KeyboardInterrupt:
        print("[red]Shutting down...[/]")
        if _event_reporter is not None:
            _event_reporter.emit(
                "run.interrupted", "run", "failed", error="Interrupted by user."
            )
        return EXIT_INTERRUPTED
    except Exception as error:
        message = format_exception(error)
        print(f"[red]Run failed: {escape(message)}[/]")
        if _event_reporter is not None:
            _event_reporter.emit("run.failed", "run", "failed", error=message)
        return EXIT_RUNTIME_ERROR
    finally:
        sys.stdout = original_stdout
        print = original_print
        ask_if_unset = original_ask_if_unset
        for module, module_print in original_module_prints.items():
            vars(module)["print"] = module_print
        _event_reporter = previous_reporter
        _event_output_enabled = previous_event_output_enabled


if __name__ == "__main__":
    raise SystemExit(main())
