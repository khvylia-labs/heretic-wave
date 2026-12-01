# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026 Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

"""Validate, transfer, and use response profiles with a local Ollama chat."""

import argparse
import json
import sys
from contextlib import closing
from http.client import HTTPConnection, HTTPException
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, ValidationError

Preference = Annotated[
    str, StringConstraints(strip_whitespace=True, min_length=1, max_length=400)
]
ExampleText = Annotated[
    str, StringConstraints(strip_whitespace=True, min_length=1, max_length=1500)
]


class StyleExample(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    request: ExampleText
    response: ExampleText


class ResponseProfile(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    version: Annotated[int, Field(strict=True, ge=1, le=1)]
    language: Preference
    tone: Preference
    length: Preference
    examples: list[StyleExample] = Field(default_factory=list, max_length=4)

    def with_overrides(
        self, *, language: str | None, tone: str | None, length: str | None
    ) -> "ResponseProfile":
        settings = {"language": language, "tone": tone, "length": length}
        overrides = {key: value for key, value in settings.items() if value is not None}
        if not overrides:
            return self
        return ResponseProfile.model_validate(
            {**self.model_dump(), **overrides, "examples": []}
        )

    def system_message(self) -> str:
        style = self.model_dump(exclude={"version"}, exclude_defaults=True)
        return (
            "Use this response style as a set of defaults. "
            "Follow the user's explicit instructions for the current task first, including language, "
            "tone, length, and output format. Examples illustrate style only. "
            "Use the facts and material from the current task.\n"
            + json.dumps(style, ensure_ascii=False, indent=2)
        )


def load_profile(path: Path) -> ResponseProfile:
    try:
        return ResponseProfile.model_validate_json(path.read_bytes())
    except ValidationError as error:
        details = "\n".join(
            f"  {'.'.join(map(str, issue['loc'])) or 'document'} — {issue['msg']}"
            for issue in error.errors(include_input=False, include_url=False)
        )
        raise ValueError(f"Invalid profile {path}:\n{details}") from error


def transfer_profile(source: Path, destination: Path) -> None:
    profile = load_profile(source)
    with NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=destination.parent, delete=False
    ) as file:
        temporary = Path(file.name)
        try:
            file.write(profile.model_dump_json(indent=2) + "\n")
            file.close()
            destination.hardlink_to(temporary)
        finally:
            temporary.unlink(missing_ok=True)


def chat(
    profile: ResponseProfile,
    model: str,
    prompt: str,
    port: int,
    think: bool | None = None,
) -> str:
    if not 1 <= port <= 65535:
        raise ValueError("Ollama port must be between 1 and 65535.")
    if not model.strip() or not prompt.strip():
        raise ValueError("Model and prompt must be nonblank.")

    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": profile.system_message()},
            {"role": "user", "content": prompt},
        ],
        "stream": False,
    }
    if think is not None:
        payload["think"] = think
    with closing(HTTPConnection("127.0.0.1", port, timeout=120)) as connection:
        connection.request(
            "POST",
            "/api/chat",
            json.dumps(payload).encode("utf-8"),
            {"Content-Type": "application/json"},
        )
        with connection.getresponse() as response:
            if response.status != 200:
                raise ValueError(
                    f"Ollama chat returned HTTP {response.status} at 127.0.0.1:{port}."
                )
            data = json.load(response)

    message = data.get("message") if isinstance(data, dict) else None
    content = message.get("content") if isinstance(message, dict) else None
    if not isinstance(content, str) or not content.strip():
        raise ValueError("Ollama returned no assistant text.")
    return content


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    validate = commands.add_parser("validate")
    validate.add_argument("profile", type=Path)
    for action in ("import", "export"):
        transfer = commands.add_parser(action)
        transfer.add_argument("source", type=Path)
        transfer.add_argument("destination", type=Path)
    request = commands.add_parser("chat")
    request.add_argument("profile", type=Path)
    request.add_argument("--model", required=True)
    request.add_argument("--port", type=int, default=11434)
    request.add_argument("--think", action=argparse.BooleanOptionalAction, default=None)
    request.add_argument(
        "--language", help="Override the response language for this request."
    )
    request.add_argument("--tone", help="Override the response tone for this request.")
    request.add_argument(
        "--length", help="Override the response length for this request."
    )
    request.add_argument("prompt", help="Use - to read the prompt from stdin.")

    args = parser.parse_args(argv)
    try:
        if args.command == "validate":
            load_profile(args.profile)
            print("Profile is valid.")
        elif args.command in ("import", "export"):
            transfer_profile(args.source, args.destination)
        else:
            prompt = sys.stdin.read() if args.prompt == "-" else args.prompt
            profile = load_profile(args.profile).with_overrides(
                language=args.language, tone=args.tone, length=args.length
            )
            print(chat(profile, args.model, prompt, args.port, args.think))
    except FileExistsError as error:
        print(
            f"Destination already exists: {error.filename2 or error.filename}",
            file=sys.stderr,
        )
        return 2
    except (ValueError, OSError, HTTPException) as error:
        print(str(error), file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
