# Reproduction file compatibility

Heretic Wave currently reads `reproduce.json` format **version 4**. The format
version is the string `"4"`. A valid v4 manifest contains `timestamp`,
`environment`, `settings`, `parameters`, `scores`, and `hashes`; the `system`
section is optional. The reader reports the source path and the broken field for
invalid input.

Versions 1–3 are not read by this release. Their settings and trial data came
from earlier schemas, so Wave does not guess at a conversion. Use the Heretic or
Wave release that created the file, or translate its configuration using
[`migration_v1_to_v2.md`](migration_v1_to_v2.md) and create a new v4 reproduction
bundle. Keep the original files while doing so:

```sh
cp reproduce/reproduce.json reproduce/reproduce.legacy.json
cp reproduce/config.toml reproduce/config.legacy.toml
```

The compatibility examples are in
[`tests/fixtures/compatibility/`](../tests/fixtures/compatibility/):
`reproduce_v4.json` is a supported manifest, `reproduce_v3.json` is rejected
with a version-specific migration message, and `malformed_reproduce.json` shows
the local syntax error. The fixtures are small structural examples, not model
reproduction runs.

## Manifest and study journal are separate formats

`reproduce.json` is a versioned manifest consumed by `--reproduce`. The
`*.jsonl` checkpoint alongside it is an Optuna study journal containing trial
history. Optuna owns that journal format; it is loaded through `JournalStorage`
and is not parsed or converted as a reproduction manifest. The exact Optuna
version is recorded in the bundle's `requirements.txt`. Keep the journal as an
original historical artifact when migrating a bundle.

The reader validates the manifest and compares environment requirements using a
temporary normalized copy. It leaves the recorded manifest, including legacy
package names and additional historical fields, intact.
