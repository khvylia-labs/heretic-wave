# SPDX-License-Identifier: AGPL-3.0-or-later
"""Validate and partition curated supervised engineering examples."""
import argparse
import hashlib
import json
import unicodedata
from pathlib import Path


def normalize(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def prepare(rows, excluded=()):
    seen = {}
    blocked = {normalize(p) for p in excluded}
    train, validation = [], []
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Expected object")
        for field in ("prompt", "answer", "source", "license", "group"):
            if not isinstance(row.get(field), str) or not row[field].strip():
                raise ValueError("Missing field: " + field)
        key = normalize(row["prompt"])
        if key in blocked:
            raise ValueError("Evaluation prompt leakage")
        if key in seen:
            if seen[key] != row:
                raise ValueError("Conflicting duplicate prompt")
            continue
        seen[key] = row
        digest = hashlib.sha256(normalize(row["group"]).encode()).digest()
        target = validation if int.from_bytes(digest[:8], "big") % 5 == 0 else train
        target.append(row)
    return train, validation


def read(path):
    with path.open("rb") as stream:
        raw = stream.read(8_000_001)
    if len(raw) > 8_000_000:
        raise ValueError("Dataset too large")
    return [json.loads(line) for line in raw.decode("utf-8").splitlines() if line.strip()]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--exclude", type=Path, action="append", required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    train, validation = prepare(read(args.input), (r["prompt"] for path in args.exclude for r in read(path)))
    if not train or not validation:
        p.error("Both partitions must contain examples")
    args.output.mkdir(parents=True, exist_ok=False)
    manifest = {}
    for name, rows in (("train", train), ("validation", validation)):
        raw = "".join(json.dumps(r, ensure_ascii=False, sort_keys=True, allow_nan=False)+"\n" for r in rows).encode()
        (args.output / (name+".jsonl")).write_bytes(raw)
        manifest[name] = {"count": len(rows), "sha256": hashlib.sha256(raw).hexdigest()}
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2)+"\n")
    print(json.dumps(manifest))


if __name__ == "__main__":
    main()
