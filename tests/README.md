# Test Guide

This directory contains two kinds of tests:

1. **Reproducibility tests**: end-to-end tests that verify whether your new changes affect a model's reproducibility. See [Reproducibility tests](#1-reproducibility-tests).
2. **Unit tests**: tests for individual units of heretic. See [Unit tests](#2-unit-tests).

## CI support matrix

The quick checks in [`.github/workflows/ci.yml`](../.github/workflows/ci.yml) run on
pushes to `master` and pull requests targeting `master`. They install the locked
dependencies, run formatting, lint, type and unit checks, build the wheel, install
that wheel, and invoke both CLI entry points. They do not download model weights.
Model regressions are run explicitly from a Linux CPU host with the command below;
there is no automatic model job in GitHub Actions.

| Target | Automated quick checks | Model/hash regressions | Where to run |
| --- | --- | --- | --- |
| Linux x86_64, CPU | Yes: Python 3.10, 3.12 and 3.15 on `ubuntu-24.04`. | No automatic job. | On a Linux CPU node, from the repo root run `uv sync --locked --all-extras --dev` then `uv run tests/run_tests.py --hash-label ci`. This uses `SHA256SUMS.ci*`, falling back to `SHA256SUMS.linux*` only where CI hashes are absent. |
| macOS arm64 | Yes: Python 3.12 on `macos-15`. | No automatic model job. A local baseline exists for `gemma-3`; other fixtures need their own Apple Silicon baselines. | Run a focused replay on Apple Silicon with `uv run --project . --directory tests/gemma-3 heretic` and compare against `tests/gemma-3/SHA256SUMS.macos`. |
| CUDA | No configured CUDA or self-hosted GPU runner. | No automatic job. | On a CUDA host, sync the locked environment, replace the CPU PyTorch wheels, then run the command below. |

The lockfile and the successful baseline install cover CPython 3.12 on this
Apple-Silicon checkout. GitHub's [hosted-runner reference](https://docs.github.com/en/actions/reference/runners/github-hosted-runners)
lists `macos-15` as an arm64 M1 runner. The Linux jobs exercise the declared minimum (3.10), that
verified version (3.12), and the declared newest version (3.15); the hosted results
for this workflow are available in GitHub Actions after a push or pull request. The standard
macOS workflow label is `macos-15` (arm64). A GPU Actions runner requires a separately
provisioned [larger runner](https://docs.github.com/en/actions/reference/runners/larger-runners)
or self-hosted runner; none is configured in this repository.

`tests/gemma-3/SHA256SUMS.macos` records the normal run and an offline-cache run.
Both completed with the same trial parameters, but produced different weight and
tokenizer metadata hashes; the test runner treats repeated filenames as accepted
alternatives. Other macOS model outputs remain unverified.

Keep Hugging Face downloads between explicit model replays by setting a persistent
cache directory before running the test command:

```bash
export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"
export HF_HUB_CACHE="$HF_HOME/hub"
uv sync --locked --all-extras --dev
uv run tests/run_tests.py --hash-label ci
```

The cache stores downloaded Hub models and datasets. A future hosted model job should
persist `HF_HOME` with a cache key based on the OS, architecture, `uv.lock`, and
`tests/**/config.toml`; ordinary CI does not restore or save model weights.

For CUDA, first sync the locked environment, then replace the PyTorch CPU wheels with
the CUDA build selected for the installed driver/runtime. Keep the test subprocesses
from syncing the CPU lock over those wheels:

```bash
uv sync --locked --all-extras --dev
uv pip install --python .venv/bin/python --reinstall --no-deps \
  --index-url https://download.pytorch.org/whl/cuXXX torch torchvision
uv run --no-sync tests/run_tests.py
```

Replace `cuXXX` with the CUDA index supported by the target host. This path is a
manual recipe, not an automatic CI job.

The model job caches Hugging Face downloads under its `HF_HOME`; cache keys
include `uv.lock` and `tests/**/config.toml`, so dependency or model-config changes
start a fresh cache. Each model test must pin its model revision with the immutable
commit SHA in `model_commit` (including classifier models); do not use a branch or
tag as a reproducibility pin. CI checksums can vary by Python, PyTorch, operating
system and hardware, so add a new `SHA256SUMS.<label>` file when capturing a new
platform baseline.

## 1. Reproducibility tests

Whenever we change any code-logic related to `src/heretic/model.py`, `src/heretic/main.py`, `src/heretic/modifier.py`, `src/heretic/evaluator.py` *(operations, modifier, evaluation, batch size, etc.)*, or `src/heretic/config.py`, `src/heretic/plugin.py`, `src/heretic/utils.py`, `src/heretic/scorer.py` *(settings, plugin interface, response prefix, chat template, etc.)*, or **anything** which can affect a model's *reproducibility*, use these tests which are designed to verify that those changes do *not* affect reproducibility, unless they *are* meant to.

For example, when fixing bugs *(e.g. fixing the `response_prefix` logic in `src/heretic/main.py`, which **changes** the previous behavior)*. Such changes will affect the reproducibility of the models, and in such cases, you may update the hash for the files that differ from their existing hash as mentioned in the existing model's `SHA256SUMS.LABEL` file.

### How to test

```bash
uv run run_tests.py
```

### How to add a new test

You may add a new test case with a new model when implementing new plugins *(e.g. a new modifier, a new scorer, etc.)*, or when testing different optimization choices / non-default values *(e.g. different value of `row_normalization` in `src/heretic/modifiers/abliteration.py`, different value of `lora_rank` in `src/heretic/modifiers/ara.py`, etc.)*.

1. Choose any model from [tiny-random](https://huggingface.co/tiny-random) org which provides tiny models useful for debugging.

* **Example**: [tiny-random/minicpm5](https://huggingface.co/tiny-random/minicpm5).

2. Clone that model repository using **Git** and generate the `SHA256SUMS.LABEL` file using the `sha256sum` tool:

> [!IMPORTANT]
> Delete the unnecessary files such as `README.md` and `.gitattributes` before generating the hash file.

* **On Linux**:

```bash
sha256sum -b * > ../SHA256SUMS.LABEL
```

* **On Windows**:

```bash
sha256sum * | Out-File -Encoding utf8NoBOM ../SHA256SUMS.LABEL
```

Where `LABEL` describes the type of system you are running the tests on.

**Example**: 

- `SHA256SUMS.windows` (For windows)
- `SHA256SUMS.ci` (For GitHub CI)
- `SHA256SUMS.linux` (For linux)

> [!TIP]
> On Windows, `sha256sum` is generally pre-installed by **Git for Windows**.

* **Verify with**:

```bash
Get-Command sha256sum
```

* **Expected**:

```bash
CommandType     Name                                               Version    Source
-----------     ----                                               -------    ------
Application     sha256sum.exe                                      0.0.0.0    C:\Program Files\Git\usr\bin\sha256sum...
```

> [!NOTE]
> You must use Windows PowerShell `v7.x` not the core which is `v5.1`. This is required for `-Encoding utf8NoBOM` to work.
>
> See [Differences between Windows PowerShell 5.1 and PowerShell 7.x](https://learn.microsoft.com/en-us/powershell/scripting/whats-new/differences-from-windows-powershell?view=powershell-7.6) documentation.

3. Run the tests with:

```bash
uv run run_tests.py
```

The output hashes should **FAIL** against the `Valid hashes` in `SHA256SUMS.LABEL` file of the test model you added. This is **expected** since Heretic modifies the model. Without **Step 2**, the test model's folder will simply be ignored because it will not have a checksums file to compare against.

4. After that, go to the output folder `TEST_MODEL_DIR/model` and re-generate the actual hashes based on the system you are using.

```bash
cd TEST_MODEL_DIR/model
sha256sum -b * > ../SHA256SUMS.LABEL  # or use windows command.
```

5. Re-run the tests with:

```bash
uv run run_tests.py
```

This time, the tests should **PASS** because we added the new hashes which are *expected* to be reproduced on the same system.

6. After that, push the `SHA256SUMS.LABEL` files and run `uv run tests/run_tests.py --hash-label ci` on a Linux CPU host. CI selects `SHA256SUMS.ci*`; cases without a CI file use `SHA256SUMS.linux*`.

> [!NOTE]
> Model regressions are explicit local runs and are not part of push/PR CI. Quick CI runs for pull requests targeting `master` and pushes to `master`.

Since **PyTorch** does *not* guarantee exact cross-system reproducibility regardless of configuration, multiple valid hashes can be provided for each output file. The above update must be performed for each `TEST_MODEL_DIR` and on each type of system *(or at least your system plus the GitHub CI, e.g. Linux or Windows + GitHub CI)*.

For this, copy the `Actual hash` value for *each* **unidentical** file into a new `SHA256SUMS.ci` file.

7. After that, push the `SHA256SUMS.ci` files and repeat the Linux CPU model command.

This time the tests *should* **PASS** because we added the new hashes which are *expected* to be reproduced on the CI.

> [!NOTE]
> The GitHub CI is usually non-deterministic across different Python versions on which we run the tests, probably due to their internal infrastructure.
>
> Due to this, if the tests constantly fail due to hash mismatch for one or more Python versions *(e.g. Python 3.12 and Python 3.14)*, then you may add **alternate** hashes for the same system, i.e. for the GitHub CI.
>
> For example, `SHA256SUMS.ci2` and `SHA256SUMS.ci3` files.

## 2. Unit tests

The unit tests are written with Python's built-in `unittest` framework.

```bash
cd tests
python -m unittest
```
