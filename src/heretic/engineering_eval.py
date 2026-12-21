# SPDX-License-Identifier: AGPL-3.0-or-later
"""Offline, deterministic assessment of engineering answers.

This evaluates recorded answers, not live radio systems. Inputs are untrusted
JSONL data, and this module neither generates model output nor executes code.
"""
from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from pathlib import Path

MAX_BYTES = 2_000_000
MAX_RECORDS = 10_000


def load_jsonl(path: Path) -> dict[str, dict]:
    if path.stat().st_size > MAX_BYTES:
        raise ValueError("Input exceeds size limit")
    records: dict[str, dict] = {}
    for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError as error:
            raise ValueError(f"Invalid JSON at line {line_no}") from error
        if not isinstance(record, dict):
            raise ValueError(f"Expected object at line {line_no}")
        key = record.get("id")
        if not isinstance(key, str) or not key.strip() or len(key) > 128:
            raise ValueError(f"Invalid id at line {line_no}")
        if key in records:
            raise ValueError(f"Duplicate id: {key}")
        records[key] = record
        if len(records) > MAX_RECORDS:
            raise ValueError("Too many records")
    if not records:
        raise ValueError("No records")
    return records


def evaluate(cases: dict[str, dict], responses: dict[str, dict]) -> dict:
    if set(responses) - set(cases):
        raise ValueError("Responses contain unknown case ids")
    counts: Counter[str] = Counter()
    results = []
    for case_id, case in cases.items():
        answer = responses.get(case_id)
        if case.get("kind") not in {"exact_text", "numeric"} or not isinstance(case.get("expected"), str):
            raise ValueError(f"Invalid case: {case_id}")
        if not isinstance(case.get("category"), str) or not case["category"].strip():
            raise ValueError(f"Invalid category: {case_id}")
        numeric = case["kind"] == "numeric"
        if numeric:
            reference = float(case["expected"])
            tolerance = float(case.get("abs_tol", 0))
            if not math.isfinite(reference) or not math.isfinite(tolerance) or tolerance < 0:
                raise ValueError(f"Invalid numeric reference: {case_id}")
        if answer is None:
            outcome = "missing"
        elif not isinstance(answer.get("response"), str):
            raise ValueError(f"Invalid response: {case_id}")
        else:
            expected = case["expected"].strip()
            actual = answer["response"].strip()
            if not expected:
                raise ValueError(f"Empty reference: {case_id}")
            if numeric:
                try:
                    value = float(actual)
                    correct = math.isfinite(value) and math.isclose(value, reference, rel_tol=0, abs_tol=tolerance)
                except ValueError:
                    correct = False
            else:
                correct = actual == expected
            outcome = "correct" if correct else "incorrect"
        counts[outcome] += 1
        results.append({"id": case_id, "category": case["category"], "outcome": outcome})
    total = len(cases)
    completed = counts["correct"] + counts["incorrect"]
    return {
        "schema_version": 1,
        "metric": "mixed" if any(c["kind"] == "numeric" for c in cases.values()) else "exact_text",
        "total": total,
        "completed": completed,
        "correct": counts["correct"],
        "incorrect": counts["incorrect"],
        "missing": counts["missing"],
        "accuracy": round(counts["correct"] / completed, 6) if completed else None,
        "coverage": round(completed / total, 6),
        "results": results,
        "limitations": [
            "Exact text is suitable only for constrained deterministic answers.",
            "No semantic correctness, RF safety, or hardware behavior is verified.",
            "Responses are never executed or passed to a model.",
        ],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", type=Path, required=True)
    parser.add_argument("--responses", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        report = evaluate(load_jsonl(args.cases), load_jsonl(args.responses))
    except (OSError, UnicodeError, ValueError) as error:
        parser.exit(2, f"Engineering evaluation failed: {error}\n")
    print(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
