# HW-102 — Heretic Wave identity verification

Rechecked 2026-11-30 against the current `master` checkout. The original HW-102
task prompt is not present in this repository; this report verifies the identity
changes represented by commit `e5b40b77d9cc1ac1d37f906934d9be4d09ef8e24`
(`feat: give Heretic Wave its own identity`). That commit is an ancestor of the
current `HEAD`.

## Evidence

- `pyproject.toml` names the distribution `heretic-wave`, points project URLs to
  `khvylia-labs/heretic-wave`, and exposes both `heretic-wave` and the retained
  `heretic` command.
- `README.md` presents Heretic Wave and links to the fork.
- `src/heretic/main.py` displays the Wave name and reads the `heretic-wave`
  distribution version.
- `src/heretic/system.py` identifies the installed distribution as
  `heretic-wave`; reproduction comparison retains `heretic-llm` as a historical
  package name.

## Verification

| Check | Result | Evidence |
| --- | --- | --- |
| Source identity assertions | PASS | Parsed `pyproject.toml` and checked the distribution name, both console entry points, README fork URL, CLI version lookup, and runtime distribution name. |
| Commit presence | PASS | `e5b40b7` is an ancestor of the current `HEAD`. |
| Installed package metadata | PASS | `.venv` reports `heretic-wave 2.2.0.dev0`; `heretic-llm` is no longer installed. |
| Wheel metadata and entry points | PASS | `dist/heretic_wave-2.2.0.dev0-py3-none-any.whl` contains `Name: heretic-wave` and both console scripts. |
| Console help | PASS | `.venv/bin/heretic-wave --help` and `.venv/bin/heretic --help` both returned usage. |
| CLI compatibility error | PASS | Both command names ran the v3 fixture through the real entry point and displayed the unsupported version and migration path. |

The exact original HW-102 acceptance criteria should still be checked if that
task prompt becomes available.
