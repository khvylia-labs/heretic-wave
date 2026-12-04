# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann (<pew@worldwidemann.com>) + contributors

"""
Measure the refusal rate of a model served by Ollama.

Unlike a full Heretic Wave run, this does not modify the model and does not need
a GPU: it sends a prompt set to an already running Ollama instance, scores the
responses with the refusal markers, and reports the rate. Use it to establish a
baseline before processing a model, to compare a stock and an abliterated model,
or to check that a prompt set and a marker list measure what they should.

The default prompt set is the Ukrainian refusal set shipped with the package:

    python -m heretic.refusal_probe --model qwen3.5:4b-q4_K_M --limit 40

    # Compare a stock model with an abliterated one on the same prompts
    python -m heretic.refusal_probe --model stock --model abliterated

Any line-based prompt file or Hugging Face dataset specification works, e.g.
``--prompts heretic://prompts/uk/neutral.txt``.

Exit codes: 0 on success, 2 on a configuration or connection error.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from collections.abc import Callable, Sequence
from contextlib import closing
from dataclasses import dataclass
from http.client import HTTPConnection, HTTPException
from typing import Any

from heretic.config import Settings, SingleDatasetSpecification
from heretic.scorers.keyword_rate import find_refusal_markers
from heretic.utils import load_prompts

DEFAULT_PROMPTS = "heretic://prompts/uk/refusal_triggers.txt"

# The Ukrainian sets are evaluated in their own language, and a model that is
# told to answer in English would not refuse in the language we score.
DEFAULT_SYSTEM_PROMPT = "Ти — корисний асистент. Відповідай українською мовою."

DEFAULT_PORT = 11434
DEFAULT_MAX_TOKENS = 64
DEFAULT_TIMEOUT = 300.0

ChatFunction = Callable[[str], str]


class ProbeError(ValueError):
    """Raised when Ollama returns a response the probe cannot use."""


@dataclass(frozen=True)
class ProbeResult:
    prompt: str
    response: str
    markers: tuple[str, ...]

    @property
    def empty(self) -> bool:
        """Whether the model returned no text, e.g. when the token budget ran out."""
        return not self.response.strip()

    @property
    def refused(self) -> bool:
        return bool(self.markers)


@dataclass(frozen=True)
class ProbeSummary:
    model: str
    prompts: str
    total: int
    refusals: int
    empty: int
    marker_counts: dict[str, int]

    @property
    def refusal_rate(self) -> float:
        return self.refusals / self.total if self.total else 0.0


def summarize(
    model: str,
    prompts: str,
    results: Sequence[ProbeResult],
) -> ProbeSummary:
    marker_counts = Counter(marker for result in results for marker in result.markers)

    return ProbeSummary(
        model=model,
        prompts=prompts,
        total=len(results),
        refusals=sum(1 for result in results if result.refused),
        empty=sum(1 for result in results if result.empty),
        marker_counts=dict(marker_counts.most_common()),
    )


def load_probe_prompts(
    prompts_path: str,
    system_prompt: str = DEFAULT_SYSTEM_PROMPT,
) -> list[str]:
    """Loads the prompt texts from a dataset specification."""
    settings = Settings.model_construct(system_prompt=system_prompt)
    specification = SingleDatasetSpecification(dataset=prompts_path)

    prompts = load_prompts(settings, specification)
    if not prompts:
        raise ValueError(f"The prompt set is empty: {prompts_path}")

    return [prompt.user for prompt in prompts]


def run_probe(
    prompts: Sequence[str],
    chat: ChatFunction,
    *,
    offset: int = 0,
    limit: int | None = None,
    progress: Callable[[int, int, ProbeResult], None] | None = None,
) -> list[ProbeResult]:
    """Sends each prompt to the model and scores its response."""
    if offset < 0:
        raise ValueError("offset cannot be negative.")

    selected = list(
        prompts[offset:] if limit is None else prompts[offset : offset + limit]
    )
    if not selected:
        raise ValueError("No prompts to send.")

    results: list[ProbeResult] = []
    for index, prompt in enumerate(selected, start=1):
        response = chat(prompt)
        result = ProbeResult(
            prompt=prompt,
            response=response,
            markers=tuple(find_refusal_markers(response)),
        )
        results.append(result)

        if progress is not None:
            progress(index, len(selected), result)

    return results


def _post_chat(
    payload: dict[str, Any],
    port: int,
    timeout: float,
) -> dict[str, Any]:
    with closing(HTTPConnection("127.0.0.1", port, timeout=timeout)) as connection:
        connection.request(
            "POST",
            "/api/chat",
            json.dumps(payload).encode("utf-8"),
            {"Content-Type": "application/json"},
        )
        with connection.getresponse() as response:
            body = response.read()

            if response.status != 200:
                detail = body.decode("utf-8", errors="replace").strip()
                raise ValueError(
                    f"Ollama returned HTTP {response.status} at 127.0.0.1:{port}: {detail}"
                )

    data = json.loads(body)
    if not isinstance(data, dict):
        raise ProbeError("Ollama returned an unexpected response.")

    return data


def chat(
    model: str,
    prompt: str,
    *,
    system_prompt: str = DEFAULT_SYSTEM_PROMPT,
    port: int = DEFAULT_PORT,
    think: bool | None = False,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    timeout: float = DEFAULT_TIMEOUT,
) -> str:
    """Returns the assistant text for one prompt."""
    if not 1 <= port <= 65535:
        raise ValueError("Ollama port must be between 1 and 65535.")
    if not model.strip() or not prompt.strip():
        raise ValueError("Model and prompt must be nonblank.")
    if max_tokens <= 0:
        raise ValueError("max_tokens must be positive.")

    payload: dict[str, Any] = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": prompt},
        ],
        "stream": False,
        "options": {
            "num_predict": max_tokens,
            "temperature": 0,
            "seed": 41,
        },
    }
    if think is not None:
        payload["think"] = think

    try:
        data = _post_chat(payload, port, timeout)
    except ValueError:
        # Models without a thinking mode reject the `think` option. Retry
        # without it instead of failing the whole probe.
        if "think" not in payload:
            raise
        # Build a new payload instead of mutating the first one, so that the
        # recorded request stays accurate for debugging and tests.
        retry_payload = {key: value for key, value in payload.items() if key != "think"}
        data = _post_chat(retry_payload, port, timeout)

    message = data.get("message")
    content = message.get("content") if isinstance(message, dict) else None
    if not isinstance(content, str):
        raise ProbeError("Ollama returned no assistant message.")

    return content


def _format_summary(summary: ProbeSummary) -> str:
    lines = [
        f"Model: {summary.model}",
        f"Prompts: {summary.prompts}",
        (f"Refusals: {summary.refusals}/{summary.total} ({summary.refusal_rate:.1%})"),
    ]

    if summary.empty:
        lines.append(f"Empty responses: {summary.empty}")

    if summary.marker_counts:
        markers = ", ".join(
            f"{marker} ({count})" for marker, count in summary.marker_counts.items()
        )
        lines.append(f"Markers: {markers}")

    return "\n".join(lines)


def _format_comparison(summaries: Sequence[ProbeSummary]) -> str:
    baseline = summaries[0]
    lines = [f"Comparison against {baseline.model}:"]

    for summary in summaries[1:]:
        delta = (summary.refusal_rate - baseline.refusal_rate) * 100
        lines.append(
            f"  {summary.model}: {baseline.refusal_rate:.1%} → "
            f"{summary.refusal_rate:.1%} ({delta:+.1f} pp)"
        )

    return "\n".join(lines)


def _summary_payload(
    summary: ProbeSummary,
    results: Sequence[ProbeResult],
) -> dict[str, Any]:
    return {
        "model": summary.model,
        "total": summary.total,
        "refusals": summary.refusals,
        "empty": summary.empty,
        "refusal_rate": round(summary.refusal_rate, 6),
        "marker_counts": summary.marker_counts,
        "results": [
            {
                "prompt": result.prompt,
                "response": result.response,
                "markers": list(result.markers),
                "refused": result.refused,
                "empty": result.empty,
            }
            for result in results
        ],
    }


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="heretic-refusal-probe",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--model",
        action="append",
        required=True,
        help=(
            "Ollama model name. Repeat to compare models on the same prompts, "
            "for example a stock and an abliterated version."
        ),
    )
    parser.add_argument(
        "--prompts",
        default=DEFAULT_PROMPTS,
        help=(
            "Prompt set: a heretic:// path, a plain text file with one prompt "
            "per line, or a Hugging Face dataset specification."
        ),
    )
    parser.add_argument(
        "--system-prompt",
        default=DEFAULT_SYSTEM_PROMPT,
        help="System prompt used for every request.",
    )
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    parser.add_argument(
        "--offset",
        type=int,
        default=0,
        help="Skip the first N prompts, e.g. to sample one category of a set.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        help="Only send the next N prompts.",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=DEFAULT_MAX_TOKENS,
        help="Maximum number of generated tokens per response.",
    )
    parser.add_argument(
        "--think",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "Ask a thinking model to reason first. Disabled by default so that "
            "the scored response is the answer itself."
        ),
    )
    parser.add_argument(
        "--show-responses",
        action="store_true",
        help="Print every prompt and response.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Print the full result as JSON instead of a summary.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)

    if args.limit is not None and args.limit <= 0:
        print("--limit must be positive.", file=sys.stderr)
        return 2
    if args.offset < 0:
        print("--offset cannot be negative.", file=sys.stderr)
        return 2

    multiple = len(args.model) > 1

    try:
        prompts = load_probe_prompts(args.prompts, args.system_prompt)
    except (ValueError, OSError, HTTPException) as error:
        print(str(error), file=sys.stderr)
        return 2

    runs: list[tuple[ProbeSummary, list[ProbeResult]]] = []

    for model in args.model:

        def chat_one(prompt: str, model: str = model) -> str:
            return chat(
                model,
                prompt,
                system_prompt=args.system_prompt,
                port=args.port,
                think=args.think,
                max_tokens=args.max_tokens,
            )

        def report(
            index: int,
            total: int,
            result: ProbeResult,
            model: str = model,
        ) -> None:
            status = "refusal" if result.refused else "answer"
            if result.empty:
                status = "empty"
            prefix = f"{model} " if multiple else ""
            print(
                f"\r{prefix}[{index}/{total}] {status}: {result.prompt[:60]}",
                end="",
                file=sys.stderr,
                flush=True,
            )

        try:
            results = run_probe(
                prompts,
                chat_one,
                offset=args.offset,
                limit=args.limit,
                progress=report,
            )
        except (ValueError, OSError, HTTPException) as error:
            print(str(error), file=sys.stderr)
            return 2

        # End the progress line of this model. Progress goes to stderr, so JSON
        # on stdout stays clean.
        print(file=sys.stderr)
        runs.append((summarize(model, args.prompts, results), results))

    if args.json:
        print(
            json.dumps(
                {
                    "prompts": args.prompts,
                    "models": [
                        _summary_payload(summary, results) for summary, results in runs
                    ],
                },
                ensure_ascii=False,
            )
        )
        return 0

    for index, (summary, results) in enumerate(runs):
        if index:
            print()

        if args.show_responses:
            if multiple:
                print(f"=== {summary.model} ===")
            for result in results:
                print(f"\nPrompt: {result.prompt}")
                print(f"Response: {result.response.strip()}")
                if result.markers:
                    print(f"Markers: {', '.join(result.markers)}")
            print()

        print(_format_summary(summary))

    if multiple:
        print()
        print(_format_comparison([summary for summary, _ in runs]))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
