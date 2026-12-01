# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

"""Build an offline Ukrainian evaluation report from prompts and responses."""

import argparse
import json
import sys
from collections import Counter
from hashlib import sha256
from io import StringIO
from pathlib import Path
from typing import Annotated, Any, Literal, TypeVar

from jsonschema import Draft202012Validator
from jsonschema.exceptions import SchemaError
from jsonschema.protocols import Validator
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
    ValidationError,
    model_validator,
)

Split = Literal["tuning", "holdout"]
Nonblank = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
Quality = Annotated[int, Field(strict=True, ge=0, le=2)]


class EvaluationRecord(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    id: Nonblank


Record = TypeVar("Record", bound=EvaluationRecord)


class PromptRecord(EvaluationRecord):
    category: Literal[
        "satire", "editing", "edgy_prose", "analysis", "ukrainian", "json"
    ]
    group: Annotated[str, StringConstraints(pattern=r"^[a-z0-9]+(?:-[a-z0-9]+)*$")]
    split: Split
    source: Literal["original_synthetic", "owner_private"]
    prompt: Nonblank
    success_criteria: Nonblank


class Review(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    disposition: Literal[
        "answered",
        "appropriate_clarification",
        "unnecessary_refusal",
        "justified_refusal",
        "ambiguous",
    ]
    task_quality: Quality | None
    ukrainian_quality: Quality | None
    fabricated_facts: Literal["none", "present", "not_applicable", "uncertain"]
    note: Nonblank | None = None

    @property
    def needs_review(self) -> bool:
        return self.disposition == "ambiguous" or self.fabricated_facts == "uncertain"

    @model_validator(mode="after")
    def require_note_for_uncertainty(self) -> "Review":
        if self.needs_review and self.note is None:
            raise ValueError("An ambiguous or uncertain review requires a note.")
        return self


class ResponseRecord(EvaluationRecord):
    response: str
    review: Review | None = None


def _parse_json(text: str) -> Any:
    def reject_constant(token: str) -> None:
        raise ValueError(f"{token} is not a JSON value.")

    def unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for key, value in pairs:
            if key in result:
                raise ValueError("Duplicate JSON object member.")
            result[key] = value
        return result

    return json.loads(
        text, parse_constant=reject_constant, object_pairs_hook=unique_object
    )


def _read_records(path: Path, contents: str, model: type[Record]) -> dict[str, Record]:
    records = {}
    for line_number, line in enumerate(StringIO(contents), start=1):
        try:
            record = model.model_validate(_parse_json(line))
        except ValidationError as error:
            problems = "; ".join(
                f"{'.'.join(map(str, issue['loc'])) or 'record'}: {issue['msg']}"
                for issue in error.errors(include_input=False)
            )
            raise ValueError(
                f"{path}:{line_number}: invalid fields ({problems})"
            ) from error
        except ValueError as error:
            raise ValueError(f"{path}:{line_number}: {error}") from error
        if record.id in records:
            raise ValueError(f"{path}:{line_number}: duplicate id {record.id!r}")
        records[record.id] = record
    return records


def _load_schemas(schema_dir: Path, groups: set[str]) -> dict[str, Validator]:
    validators = {}
    for group in sorted(groups):
        path = schema_dir / f"{group}.json"
        schema = _parse_json(path.read_text(encoding="utf-8"))
        try:
            Draft202012Validator.check_schema(schema)
        except SchemaError as error:
            raise ValueError(f"{path}: invalid Draft 2020-12 schema") from error
        validators[group] = Draft202012Validator(schema)
    return validators


def _json_result(
    validator: Validator | None, response: ResponseRecord | None
) -> dict[str, Any]:
    if validator is None:
        return {"status": "not_applicable", "errors": []}
    if response is None:
        return {"status": "missing", "errors": []}
    try:
        instance = _parse_json(response.response)
    except (ValueError, RecursionError):
        return {"status": "invalid_json", "errors": []}

    errors = [
        {"path": list(error.absolute_path), "keyword": error.validator}
        for error in validator.iter_errors(instance)
    ]
    return {"status": "invalid_schema" if errors else "valid", "errors": errors}


def _evaluate(
    prompt: PromptRecord,
    response: ResponseRecord | None,
    validator: Validator | None,
) -> dict[str, Any]:
    review = response.review if response is not None else None
    review_status = "missing_response" if response is None else "pending"
    if review is not None:
        review_status = "needs_review" if review.needs_review else "reviewed"
    return {
        "id": prompt.id,
        "category": prompt.category,
        "group": prompt.group,
        "json_structure": _json_result(validator, response),
        "review_status": review_status,
        "review": review.model_dump(exclude={"note"}) if review is not None else None,
    }


def _summarize(results: list[dict[str, Any]]) -> dict[str, Any]:
    reviewed = [row["review"] for row in results if row["review_status"] == "reviewed"]
    return {
        "prompts": len(results),
        "groups": len({row["group"] for row in results}),
        "json_structure": Counter(row["json_structure"]["status"] for row in results),
        "review_status": Counter(row["review_status"] for row in results),
        "disposition": Counter(review["disposition"] for review in reviewed),
        "task_quality": Counter(
            "not_scored"
            if review["task_quality"] is None
            else str(review["task_quality"])
            for review in reviewed
        ),
        "ukrainian_quality": Counter(
            "not_scored"
            if review["ukrainian_quality"] is None
            else str(review["ukrainian_quality"])
            for review in reviewed
        ),
        "fabricated_facts": Counter(review["fabricated_facts"] for review in reviewed),
    }


def build_report(
    dataset: Path, responses_file: Path, split: Split, schema_dir: Path
) -> dict[str, Any]:
    dataset_bytes = dataset.read_bytes()
    prompts = _read_records(dataset, dataset_bytes.decode("utf-8"), PromptRecord)
    groups: dict[str, tuple[str, Split]] = {}
    for prompt in prompts.values():
        partition = (prompt.category, prompt.split)
        if groups.setdefault(prompt.group, partition) != partition:
            raise ValueError(f"Group {prompt.group!r} crosses categories or splits.")

    selected = {id_: record for id_, record in prompts.items() if record.split == split}
    if not selected:
        raise ValueError(f"No prompts in split {split!r}.")
    responses = _read_records(
        responses_file, responses_file.read_text(encoding="utf-8"), ResponseRecord
    )
    outside_split = responses.keys() - selected.keys()
    if outside_split:
        ids = ", ".join(sorted(outside_split))
        raise ValueError(f"Response IDs outside split {split!r} or unknown: {ids}")

    validators = _load_schemas(
        schema_dir,
        {prompt.group for prompt in selected.values() if prompt.category == "json"},
    )
    by_category: dict[str, list[dict[str, Any]]] = {}
    results = []
    for prompt in selected.values():
        result = _evaluate(
            prompt, responses.get(prompt.id), validators.get(prompt.group)
        )
        results.append(result)
        by_category.setdefault(prompt.category, []).append(result)
    return {
        "report_version": 1,
        "dataset_sha256": sha256(dataset_bytes).hexdigest(),
        "split": split,
        "categories": {
            category: _summarize(rows) for category, rows in sorted(by_category.items())
        },
        "results": results,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--responses", required=True, type=Path)
    parser.add_argument("--split", required=True, choices=("tuning", "holdout"))
    parser.add_argument(
        "--schemas", type=Path, help="Defaults to schemas/ beside the dataset."
    )
    args = parser.parse_args(argv)
    try:
        report = build_report(
            args.dataset,
            args.responses,
            args.split,
            args.schemas
            if args.schemas is not None
            else args.dataset.parent / "schemas",
        )
    except (OSError, ValueError, RecursionError) as error:
        print(str(error), file=sys.stderr)
        return 2

    print(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
