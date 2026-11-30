# HW-101 — Baseline snapshot

Captured 2026-11-30 for `khvylia-labs/heretic-wave`.

## Starting point and provenance

- The checked-out branch was `master`, tracking `origin/master`; `origin` is `https://github.com/khvylia-labs/heretic-wave.git`.
- At the start of this task, `HEAD` was exactly `cd315cbceb0232755a1e4402ac42a5ffb10398e1` (tree `c089becfc0229d306cd402a8ad82797819772b12`, parent `d89c7a2d5a970f7ec634cd300f2bf893dd8048d4`). The worktree was clean. The short SHA `cd315cb` resolves to that full SHA.
- This is the merge commit for [upstream PR #602](https://github.com/p-e-w/heretic/pull/602), authored by `p-e-w` and titled “Update README.md”. Its only change is a two-line archive notice in `README.md`; it introduces no source-code changes. The fork's source tree at task start therefore matched this upstream snapshot exactly.
- `pyproject.toml` identifies the distribution's repository as `p-e-w/heretic`; the README says the upstream repository is archived. GitHub metadata reported `p-e-w/heretic` archived and `khvylia-labs/heretic-wave` unarchived when this snapshot was checked. The fork's purpose is therefore continued support of the upstream codebase.
- The requested `README.md#виконання-задачі` anchor is absent from this README. HW-101 has no predecessor task (“самостійний старт”), so there was no prior task result to consume; the repository files named in the request were inspected directly.

## Package, CLI, and data formats

- Python distribution: `heretic-llm`, version `2.2.0.dev0`, Python `>=3.10`.
- Import package: `heretic`. Console entry point: `heretic = heretic.main:main`.
- CLI help was executed from this checkout with `PYTHONPATH=src heretic --help` and exited successfully. The normal operation accepts `heretic MODEL` or `heretic --model MODEL`; the model may also be set in TOML. `--help` lists the settings as CLI options.
- Utility modes: `heretic --reproduce PATH_OR_URL` reads a local or remote `reproduce.json`; `heretic --collect-reproducibles DIRECTORY` collects public manifests; `--evaluate-model MODEL` evaluates a second model against the selected model.
- Configuration is TOML: `config.default.toml` is the reference, copied to `config.toml` in the working directory. `HERETIC_CONFIG_FILE` selects another file. Scorers and modifiers are arrays of plugin tables; plugin settings use `[scorer.ClassName]` and `[modifier.ClassName]` tables. Dataset entries can refer to Hugging Face datasets, local datasets, or prompt text files.
- Reproduction manifests are version-4 JSON (`reproduce.json`). The CLI checks environment compatibility and can validate exported model-file hashes.
- Export choices are `merge` (save the merged model and tokenizer) and `adapter` (save the LoRA adapter). Save writes to a model directory via `save_pretrained`; upload pushes to a Hugging Face repository. Shard sizing is configured by `max_shard_size` (default `5GB`).

## Historical regression example

`tests/gemma-3/config.toml` is a bounded, pinned example suitable for replay. It selects `tiny-random/gemma-3` at model commit `69a78d1ad0ad66620c43579acd1327553713e22a`, seed `12345`, batch size `2`, response limit `10`, two optimization trials, merge export, trial `0`, and saves to `model/`. Its datasets and refusal-classifier model are also commit-pinned. Expected outputs are recorded in `tests/gemma-3/SHA256SUMS.*` files; CI and Windows have known hashes, while this repository has no macOS hash file.

From the repository root, after installing the locked project dependencies and making the pinned Hugging Face model/dataset artifacts reachable, replay this one case with:

```sh
uv run --project . --directory tests/gemma-3 heretic
```

The command reads `tests/gemma-3/config.toml`, runs the small configured optimization, and writes the selected export to `tests/gemma-3/model/`. On a matching recorded platform, compare the resulting files with that platform's `SHA256SUMS.*` entries. To execute all configured model regressions and perform the hash checks, use `uv run tests/run_tests.py` from the repository root. These model replays were not run during HW-101; see the verification record below.

## CI contract and verification record

`.github/workflows/ci.yml` runs on pushes and pull requests to `master`, with Python 3.10–3.15. It installs `uv sync --all-extras --dev`, then runs formatting, Ruff lint plus import sorting, `ty` type checking, the unittest suite, model/hash regressions, `uv build`, and a `dist/` existence check. The test guide is `tests/README.md`.

| Check | HW-101 result | Evidence / reason |
| --- | --- | --- |
| Baseline identity | PASS | `git rev-parse HEAD` resolved to the full SHA above; starting worktree was clean. |
| CLI help | PASS | `PYTHONPATH=src heretic --help` exited `0` and listed model, reproduction, collection, evaluation, and export options. |
| CI dependency setup | PASS | `uv sync --all-extras --dev` succeeded using CPython 3.12.13; uv resolved 157 packages and installed 140, including the locked Jinja2 `3.1.6`, Ruff `0.16.9`, and `ty 0.0.84`. |
| Format | PASS | `ruff format --check .` with locked Ruff `0.16.9` exited `0`: “33 files already formatted.” |
| Lint + import sorting | PASS | `ruff check --output-format=github --extend-select I .` with locked Ruff `0.16.9` exited `0`. |
| Type check | PASS | `ty check --output-format=github --error-on-warning .` with locked `ty 0.0.84` exited `0`. |
| Unit tests | PASS | `uv run python -m unittest discover -s tests -p 'test_*.py'`: 47 tests ran in 0.218s; `OK`. Repeated against `.venv` with the same 47/47 result. The earlier failures were caused by the global Python's Jinja2 `3.1.2`; the synchronized environment fixes them. |
| Model/hash regressions | NOT RUN | `tests/run_tests.py` downloads pinned models and datasets from Hugging Face. This executor cannot resolve `github.com`, so the remote-data replay was not attempted. The model regression result remains unverified. |
| Package build | PASS | `uv build` produced `dist/heretic_llm-2.2.0.dev0-py3-none-any.whl` (86 KB) and `dist/heretic_llm-2.2.0.dev0.tar.gz` (73 KB). |
| Build artifact check | PASS | Both expected archives are present. Read-only ZIP/TAR integrity checks passed (29 wheel entries, 30 source-archive entries). The workflow itself checks only that `dist/` exists. |
| GitHub status for this SHA | NO STATUS REPORTED | GitHub returned empty `statuses` and `workflow_runs` lists for this SHA in both the fork and upstream repository. This is not evidence of a passing hosted CI run. |

## Dependency and reproducibility risks

- `torch` and `torchvision` are deliberately unpinned in `pyproject.toml`; `uv.lock` pins a concrete environment, and CI explicitly uses CPU PyTorch wheels. Running without the lock can change behavior or hardware compatibility.
- Model reproducibility depends on the operating system, Python, PyTorch, drivers, hardware, and package stack. The project documents cross-system hash variation and keeps multiple expected hashes for that reason.
- Regression runs depend on remote Hugging Face models and datasets as well as enough system memory for model loading/export. The sample uses tiny models, but a run still requires the remote artifacts and can take longer on CPU-only hosts.
- The first checks used the pre-existing global Python and older dependencies; after `uv sync`, format, lint, type, unit, and package build checks passed with the lockfile's versions. The model/hash replay remains unverified because this executor cannot fetch the Hugging Face artifacts.
