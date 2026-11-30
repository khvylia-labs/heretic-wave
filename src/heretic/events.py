# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

"""JSON Lines events for scripted Heretic Wave runs."""

import json
import math
import sys
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from numbers import Integral, Real
from pathlib import Path
from typing import Any, TextIO
from uuid import uuid4


def _json_value(value: Any) -> Any:
    """Convert event payload values into strict JSON-compatible values."""
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, bool):
        return value
    if isinstance(value, Integral):
        return int(value)
    if isinstance(value, Real):
        number = float(value)
        return number if math.isfinite(number) else None
    if isinstance(value, Mapping):
        return {str(key): _json_value(item) for key, item in value.items()}
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        return [_json_value(item) for item in value]
    if hasattr(value, "value"):
        return _json_value(value.value)
    if value is None or isinstance(value, str):
        return value
    return str(value)


class JsonlEventReporter:
    """Write one independently parseable JSON object per event."""

    def __init__(self, stream: TextIO | None = None, run_id: str | None = None) -> None:
        self.stream = stream or sys.stdout
        self.run_id = run_id or str(uuid4())

    def emit(
        self,
        event: str,
        stage: str,
        status: str,
        *,
        progress: Mapping[str, int | float | None] | None = None,
        scores: Any | None = None,
        final_path: str | Path | None = None,
        error: str | None = None,
    ) -> None:
        payload: dict[str, Any] = {
            "schema_version": 1,
            "run_id": self.run_id,
            "event": event,
            "stage": stage,
            "status": status,
            "progress": _json_value(progress),
            "scores": _json_value(scores),
            "final_path": _json_value(final_path),
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }
        if error is not None:
            payload["error"] = error

        self.stream.write(
            json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
        )
        self.stream.write("\n")
        self.stream.flush()


def emit_sample_run(reporter: JsonlEventReporter) -> None:
    """Emit a representative run sequence without model or filesystem work."""
    score_data = {
        "baseline": [{"name": "example_score", "value": 1.0, "display": "1.00"}],
        "current": [{"name": "example_score", "value": 0.5, "display": "0.50"}],
    }
    reporter.emit("run.started", "run", "started", progress={"current": 0, "total": 1})
    for stage in ("model_load", "evaluation", "optimization", "export"):
        reporter.emit(
            "stage.started", stage, "started", progress={"current": 0, "total": 1}
        )
        if stage == "optimization":
            reporter.emit(
                "stage.progress",
                stage,
                "running",
                progress={"current": 1, "total": 1},
                scores=score_data,
            )
        reporter.emit(
            "stage.completed",
            stage,
            "completed",
            progress={"current": 1, "total": 1},
            scores=score_data if stage == "evaluation" else None,
            final_path="<dry-run>/modified-model" if stage == "export" else None,
        )
    reporter.emit(
        "run.completed",
        "run",
        "completed",
        progress={"current": 1, "total": 1},
        scores=score_data,
        final_path="<dry-run>/modified-model",
    )
