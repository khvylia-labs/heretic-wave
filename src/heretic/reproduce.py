# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

import json
import platform
import random
import shutil
from collections.abc import Mapping
from dataclasses import asdict
from enum import IntEnum
from pathlib import Path
from typing import Any, Literal, TypedDict, cast
from urllib.error import URLError
from urllib.request import urlopen

import cpuinfo
import questionary
import torch
from huggingface_hub import HfApi, hf_hub_download
from huggingface_hub.utils import (
    GatedRepoError,
    disable_progress_bars,
    enable_progress_bars,
)
from questionary import Choice, Style
from rich.table import Table

from .config import Settings
from .system import (
    get_accelerator_info_dict,
    get_heretic_version_info,
    get_requirements_dict,
)
from .utils import ask_if_unset, print

SUPPORTED_REPRODUCE_VERSIONS = frozenset({"4"})
REPRODUCE_MIGRATION_GUIDE = "docs/reproducibility_compatibility.md"


class _ReproductionManifestV4Required(TypedDict):
    """The machine-readable reproduction manifest; distinct from Optuna journals."""

    version: Literal["4"]
    timestamp: str
    environment: dict[str, Any]
    settings: dict[str, Any]
    parameters: dict[str, Any]
    scores: list[dict[str, Any]]
    hashes: dict[str, str]


class ReproductionManifestV4(_ReproductionManifestV4Required, total=False):
    system: dict[str, Any]


class ReproductionFormatError(ValueError):
    """A local or downloaded reproduction file is malformed or unsupported."""


def _validate_reproduction_manifest(value: Any, source: str) -> ReproductionManifestV4:
    if not isinstance(value, dict):
        raise ReproductionFormatError(
            f"'{source}' is not a reproduce.json manifest: expected a JSON object. "
            "Optuna journal files use a separate format and cannot be passed to --reproduce."
        )

    file_version = value.get("version")
    if file_version is None:
        raise ReproductionFormatError(
            f"'{source}' has no reproduce.json format version and is not a supported manifest. "
            "Optuna study journals use a separate format and cannot be passed to --reproduce. "
            f"See {REPRODUCE_MIGRATION_GUIDE}."
        )
    if (
        not isinstance(file_version, str)
        or file_version not in SUPPORTED_REPRODUCE_VERSIONS
    ):
        raise ReproductionFormatError(
            f"Unsupported reproduce.json format version {file_version!r} in '{source}'. "
            "This Heretic Wave release supports version 4. See "
            f"{REPRODUCE_MIGRATION_GUIDE} for the migration path."
        )

    problems: list[str] = []
    required_types: dict[str, type] = {
        "timestamp": str,
        "environment": dict,
        "settings": dict,
        "parameters": dict,
        "scores": list,
        "hashes": dict,
    }
    for field, expected_type in required_types.items():
        if not isinstance(value.get(field), expected_type):
            problems.append(f"{field} must be {expected_type.__name__}")

    environment = value.get("environment")
    if isinstance(environment, dict):
        for field, expected_type in {
            "heretic": dict,
            "pytorch_version": str,
            "requirements": dict,
        }.items():
            if not isinstance(environment.get(field), expected_type):
                problems.append(f"environment.{field} must be {expected_type.__name__}")
        heretic = environment.get("heretic")
        if isinstance(heretic, dict):
            if not isinstance(heretic.get("version"), str):
                problems.append("environment.heretic.version must be str")
            metadata = heretic.get("metadata")
            if not isinstance(metadata, dict):
                problems.append("environment.heretic.metadata must be dict")
            elif metadata.get("type") not in (None, "pypi", "git", "local"):
                problems.append("environment.heretic.metadata.type is unsupported")
            elif metadata.get("type") == "git":
                for field in ("url", "commit_hash"):
                    if not isinstance(metadata.get(field), str):
                        problems.append(
                            f"environment.heretic.metadata.{field} must be str for git installs"
                        )

    settings = value.get("settings")
    if isinstance(settings, dict) and not isinstance(settings.get("model"), str):
        problems.append("settings.model must be str")

    system = value.get("system")
    if system is not None:
        if not isinstance(system, dict):
            problems.append("system must be dict when present")
        else:
            for section in ("python", "os", "cpu", "accelerators"):
                if not isinstance(system.get(section), dict):
                    problems.append(f"system.{section} must be dict")
            for section, field in (
                ("python", "version"),
                ("os", "platform"),
                ("cpu", "brand"),
                ("accelerators", "type"),
            ):
                part = system.get(section)
                if isinstance(part, dict) and field not in part:
                    problems.append(f"system.{section}.{field} is required")
            accelerators = system.get("accelerators")
            if isinstance(accelerators, dict) and accelerators.get("type"):
                for field in ("api_name", "api_version", "driver_version", "devices"):
                    if field not in accelerators:
                        problems.append(f"system.accelerators.{field} is required")
                devices = accelerators.get("devices")
                if isinstance(devices, list):
                    for index, device in enumerate(devices):
                        if not isinstance(device, dict) or "name" not in device:
                            problems.append(
                                f"system.accelerators.devices[{index}].name is required"
                            )
                else:
                    problems.append("system.accelerators.devices must be list")

    if problems:
        details = "; ".join(problems)
        raise ReproductionFormatError(
            f"Invalid reproduce.json version 4 in '{source}': {details}. "
            f"See {REPRODUCE_MIGRATION_GUIDE} for the version 4 schema."
        )

    return cast(ReproductionManifestV4, value)


def collect_reproducibles(path: str):
    print(
        f"Collecting [bold]reproduce.json[/] files from Hugging Face and storing them in [bold]{path}[/]..."
    )
    print()

    api = HfApi()

    models = api.list_models(
        filter=["heretic", "reproducible"],
        sort="created_at",
        expand=["gated", "tags"],
    )

    found = 0
    downloaded = 0

    # We're only downloading tiny files, so the progress bars are just noise.
    disable_progress_bars()

    try:
        for model in models:
            # Ignore repositories containing quantizations.
            if model.tags is not None and "gguf" in model.tags:
                continue

            if model.gated:
                try:
                    api.auth_check(model.id, repo_type="model")
                except GatedRepoError:
                    continue

            print(f"[bold]{model.id}[/]...", end="")

            user, repository = model.id.split("/")

            paths_info = api.get_paths_info(
                model.id,
                "reproduce/reproduce.json",
                expand=True,
            )
            # The reproduce.json file might not exist in the repository
            # despite the relevant tags being present.
            if not paths_info:
                print(" [yellow]no reproduce.json found[/]")
                continue

            found += 1

            commit_hash = paths_info[0].last_commit.oid  # ty: ignore[unresolved-attribute]

            file_path = (
                Path(path)
                / "huggingface.co"
                / user
                / f"{repository}-{commit_hash[:7]}.json"
            )
            if file_path.exists():
                print(" already stored")
                continue

            cache_path = hf_hub_download(
                model.id,
                "reproduce/reproduce.json",
            )

            file_path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(cache_path, file_path)
            print(" [green]downloaded[/]")

            downloaded += 1
    finally:
        enable_progress_bars()

    print()
    print(f"Found: [bold]{found}[/] files")
    print(f"Downloaded: [bold]{downloaded}[/] files")
    print(f"Already stored: [bold]{found - downloaded}[/] files")


def load_reproduction_information(path: str) -> ReproductionManifestV4:
    source = path
    try:
        if path.lower().startswith(("http://", "https://")):
            # Obtain raw download URL.
            path = path.replace("/blob/", "/raw/")  # Hugging Face, GitHub
            path = path.replace("/src/branch/", "/raw/branch/")  # Codeberg
            json_str = urlopen(path).read().decode("utf-8")
        else:
            json_str = Path(path).read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError, URLError) as error:
        raise ReproductionFormatError(
            f"Could not read reproduction file '{source}': {error}"
        ) from error

    try:
        value = json.loads(json_str)
    except json.JSONDecodeError as error:
        raise ReproductionFormatError(
            f"Invalid JSON in '{source}' at line {error.lineno}, column {error.colno}: "
            f"{error.msg}. Check this file against {REPRODUCE_MIGRATION_GUIDE}."
        ) from error

    return _validate_reproduction_manifest(value, source)


def normalize_reproduction_requirements(
    reproduction_information: Mapping[str, Any],
) -> dict[str, Any]:
    """Return comparison requirements without changing historical manifest data."""
    environment = reproduction_information["environment"]
    original_requirements = dict(environment["requirements"])
    original_requirements.pop("heretic-llm", None)
    original_requirements["heretic-wave"] = format_version_information(
        environment["heretic"]
    )
    original_requirements["torch"] = environment["pytorch_version"]
    return original_requirements


class MismatchSeverity(IntEnum):
    LOW = 1
    MEDIUM = 2
    HIGH = 3
    CRITICAL = 4

    def __rich__(self) -> str:
        match self:
            case MismatchSeverity.LOW:
                return "[green]low[/]"
            case MismatchSeverity.MEDIUM:
                return "[yellow]medium[/]"
            case MismatchSeverity.HIGH:
                return "[red]high[/]"
            case MismatchSeverity.CRITICAL:
                return "[bold red]critical[/]"
            case _:
                raise ValueError(f"unknown MismatchSeverity value: {self}")


def get_package_mismatch_severity(package_name: str) -> MismatchSeverity:
    if package_name in ["heretic-wave", "heretic-llm"]:
        return MismatchSeverity.CRITICAL
    elif package_name in [
        "torch",
        "transformers",
    ]:
        return MismatchSeverity.HIGH
    elif package_name in [
        "accelerate",
        "bitsandbytes",
        "kernels",
        "optuna",
        "peft",
        "tokenizers",
        "triton",
    ]:
        return MismatchSeverity.MEDIUM
    else:
        return MismatchSeverity.LOW


def format_version_information(version_information: dict[str, Any]) -> str:
    version = version_information["version"]
    metadata = version_information["metadata"]

    if "type" in metadata:
        match metadata["type"]:
            case "pypi":
                return version
            case "git":
                return f"{version}-git+{metadata['url']}@{metadata['commit_hash']}"
            case "local":
                # Append a random number to ensure that two local installations
                # are always considered to be different versions.
                return f"{version}-local-{random.randint(2**16, 2**17)}"
            case _:
                raise ValueError(
                    f"unknown metadata.type value in version information: {metadata['type']}"
                )
    else:
        return f"{version}-unknown-{random.randint(2**16, 2**17)}"


def check_environment(
    settings: Settings,
    reproduction_information: Mapping[str, Any],
) -> bool | None:
    mismatch_severity: MismatchSeverity | None = None

    system_mismatches = []
    package_mismatches = []

    def verify(
        mismatch_list: list[tuple[str, Any, Any, MismatchSeverity]],
        name: str,
        this: Any,
        original: Any,
        severity: MismatchSeverity,
    ):
        nonlocal mismatch_severity
        if this != original:
            mismatch_list.append((name, this, original, severity))
            if mismatch_severity is None:
                mismatch_severity = severity
            else:
                mismatch_severity = max(severity, mismatch_severity)

    if "system" in reproduction_information:
        system = reproduction_information["system"]

        verify(
            system_mismatches,
            "Python version",
            platform.python_version(),
            system["python"]["version"],
            MismatchSeverity.LOW,
        )

        verify(
            system_mismatches,
            "Operating system",
            platform.platform(),
            system["os"]["platform"],
            MismatchSeverity.LOW,
        )

        verify(
            system_mismatches,
            "CPU",
            cpuinfo.get_cpu_info().get("brand_raw"),
            system["cpu"]["brand"],
            MismatchSeverity.LOW,
        )

        accelerators = get_accelerator_info_dict()

        verify(
            system_mismatches,
            "Accelerator type",
            accelerators["type"],
            system["accelerators"]["type"],
            MismatchSeverity.HIGH,
        )

        if (
            accelerators["type"]
            and accelerators["type"] == system["accelerators"]["type"]
        ):
            verify(
                system_mismatches,
                accelerators["api_name"],
                accelerators["api_version"],
                system["accelerators"]["api_version"],
                MismatchSeverity.MEDIUM,
            )
            verify(
                system_mismatches,
                "Driver version",
                accelerators["driver_version"],
                system["accelerators"]["driver_version"],
                MismatchSeverity.MEDIUM,
            )
            verify(
                system_mismatches,
                "Devices",
                "\n".join([device["name"] for device in accelerators["devices"]]),
                "\n".join(
                    [device["name"] for device in system["accelerators"]["devices"]]
                ),
                MismatchSeverity.MEDIUM,
            )

    else:
        print(
            "[yellow]The provided JSON file does not contain system information. "
            "Some system parameters can affect reproducibility, but due to the lack of system information, "
            "Heretic is unable to verify that those parameters match the original environment. "
            "Reproduction may or may not produce a byte-for-byte identical model.[/]"
        )

    requirements = get_requirements_dict()
    requirements["heretic-wave"] = format_version_information(
        asdict(get_heretic_version_info())
    )
    requirements["torch"] = torch.__version__

    # Keep the recorded requirements intact; compare through a normalized copy.
    original_requirements = normalize_reproduction_requirements(
        reproduction_information
    )

    package_names = sorted(requirements.keys() | original_requirements.keys())

    for package_name in package_names:
        verify(
            package_mismatches,
            package_name,
            requirements.get(package_name),
            original_requirements.get(package_name),
            get_package_mismatch_severity(package_name),
        )

    if system_mismatches or package_mismatches:
        print()
        print(
            "[yellow]Your local environment doesn't perfectly match the environment "
            "used to produce the original model. The following components differ:[/]"
        )

    if system_mismatches:
        table = Table()
        table.add_column("Component")
        table.add_column("This system", overflow="fold")
        table.add_column("Original system", overflow="fold")
        table.add_column("Severity", width=8)

        for component, this, original, severity in system_mismatches:
            table.add_row(f"[bold]{component}[/]", this, original, severity)

        print()
        print("[bold]System Mismatches[/]")
        print(table)

    if package_mismatches:
        table = Table()
        table.add_column("Package")
        table.add_column("This system", overflow="fold")
        table.add_column("Original system", overflow="fold")
        table.add_column("Severity", width=8)

        for package, this, original, severity in package_mismatches:
            table.add_row(f"[bold]{package}[/]", this, original, severity)

        print()
        print("[bold]Package Mismatches[/]")
        print(table)

    if system_mismatches or package_mismatches:
        print()
        print(
            f"There is a {cast(MismatchSeverity, mismatch_severity).__rich__()} chance "
            "that reproduction won't produce a byte-for-byte identical model. "
            "However, the resulting model will very likely still behave similarly "
            "to the original model."
        )

        if settings.ignore_mismatches is None:
            print()

        return ask_if_unset(
            settings.ignore_mismatches,
            questionary.select(
                "How would you like to proceed?",
                choices=[
                    Choice(
                        title="Attempt to reproduce the model anyway",
                        value=True,
                    ),
                    Choice(
                        title="Exit program",
                        value=False,
                    ),
                ],
                style=Style([("highlighted", "reverse")]),
            ),
        )
    else:
        # There are no mismatches at all, so there is nothing to confirm.
        return True
