# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

"""Helpers for safe, compatible resumption of Optuna journal studies."""

from __future__ import annotations

import copy
import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from optuna.trial import TrialState


class CheckpointAlreadyRunning(RuntimeError):
    """Raised when another process currently owns a checkpoint run lock."""


class CheckpointRunLock:
    """An OS-released, non-blocking lock held for the lifetime of one run."""

    def __init__(self, checkpoint_path: str | Path) -> None:
        self.path = Path(f"{checkpoint_path}.lock")
        self._file: Any | None = None

    def acquire(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._file = self.path.open("a+b")
        try:
            if os.name == "nt":
                import msvcrt

                self._file.seek(0, os.SEEK_END)
                if self._file.tell() == 0:
                    self._file.write(b"\0")
                    self._file.flush()
                self._file.seek(0)
                msvcrt.locking(self._file.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(self._file.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except (BlockingIOError, OSError) as error:
            self._file.close()
            self._file = None
            raise CheckpointAlreadyRunning(
                "Another Heretic Wave process is already using this model's "
                f"checkpoint ({self.path.with_suffix('')})."
            ) from error

    def release(self) -> None:
        if self._file is None:
            return
        try:
            if os.name == "nt":
                import msvcrt

                self._file.seek(0)
                msvcrt.locking(self._file.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                import fcntl

                fcntl.flock(self._file.fileno(), fcntl.LOCK_UN)
        finally:
            self._file.close()
            self._file = None


def completed_trial_count(study: Any) -> int:
    """Count successful trials without charging failed or interrupted attempts."""

    return sum(
        trial.state == TrialState.COMPLETE for trial in study.get_trials(deepcopy=False)
    )


def fail_interrupted_trials(study: Any) -> int:
    """Close stale RUNNING trials as FAIL while preserving their journal records."""

    interrupted = [
        trial
        for trial in study.get_trials(deepcopy=False)
        if trial.state == TrialState.RUNNING
    ]
    for trial in interrupted:
        study.tell(trial.number, state=TrialState.FAIL)
    return len(interrupted)


_MUTABLE_RUN_FIELDS = frozenset(
    {
        "check_config",
        "non_interactive",
        "event_format",
        "dry_run",
        "evaluate_model",
        "collect_reproducibles",
        "study_checkpoint_dir",
        "checkpoint_action",
        "trial_index",
        "n_additional_trials",
        "model_action",
        "save_directory",
        "upload_repo_id",
        "export_strategy",
        "max_shard_size",
        "enable_shell",
        "benchmarks",
    }
)


def inherit_recorded_revisions(
    requested: Mapping[str, Any], recorded: Mapping[str, Any]
) -> dict[str, Any]:
    """Pin omitted model/dataset revisions to the exact revisions in the journal."""

    result = copy.deepcopy(dict(requested))

    def inherit(current: Any, previous: Any, key: str | None = None) -> Any:
        if key in {"model_commit", "commit"} and current is None:
            return copy.deepcopy(previous)
        if isinstance(current, dict) and isinstance(previous, Mapping):
            return {
                name: inherit(value, previous.get(name), name)
                for name, value in current.items()
            }
        if (
            isinstance(current, list)
            and isinstance(previous, list)
            and len(current) == len(previous)
        ):
            return [inherit(value, old) for value, old in zip(current, previous)]
        return current

    return inherit(result, recorded)


def restore_checkpoint_plugin_settings(
    requested: Mapping[str, Any], recorded_settings: Mapping[str, Any]
) -> dict[str, Any]:
    """Restore effective plugin defaults and pinned datasets after config matching."""

    result = copy.deepcopy(dict(requested))
    for namespace in ("scorer", "modifier"):
        if namespace in recorded_settings:
            result[namespace] = copy.deepcopy(recorded_settings[namespace])
    return result


def _without_mutable_fields(settings: Mapping[str, Any]) -> dict[str, Any]:
    return {
        key: copy.deepcopy(value)
        for key, value in settings.items()
        if key not in _MUTABLE_RUN_FIELDS
    }


def resume_configuration_differences(
    requested: Mapping[str, Any],
    recorded: Mapping[str, Any],
    *,
    allow_added_plugin_defaults: bool = False,
) -> list[str]:
    """Return paths whose requested run configuration differs from the journal.

    Legacy journals stored plugin defaults in their settings snapshot without a
    separate user-configuration snapshot, so those defaults may be ignored there.
    """

    requested = _without_mutable_fields(requested)
    recorded = _without_mutable_fields(recorded)
    differences: list[str] = []

    def compare(path: str, current: Any, previous: Any, configured_only: bool) -> None:
        if isinstance(current, Mapping) and isinstance(previous, Mapping):
            keys = (
                current.keys() if configured_only else current.keys() | previous.keys()
            )
            for key in sorted(keys):
                child_path = f"{path}.{key}" if path else str(key)
                if key not in current or key not in previous:
                    differences.append(child_path)
                else:
                    compare(
                        child_path,
                        current[key],
                        previous[key],
                        configured_only,
                    )
            return
        if current != previous:
            differences.append(path)

    for key in sorted(requested.keys() | recorded.keys()):
        if (
            allow_added_plugin_defaults
            and key in {"scorer", "modifier"}
            and key not in requested
        ):
            continue
        if key not in requested or key not in recorded:
            differences.append(key)
        else:
            compare(
                key,
                requested[key],
                recorded[key],
                configured_only=(
                    allow_added_plugin_defaults and key in {"scorer", "modifier"}
                ),
            )
    return differences
