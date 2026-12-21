# SPDX-License-Identifier: AGPL-3.0-or-later
"""Export prepared engineering data for supervised fine-tuning."""
import argparse
import hashlib
import json
from pathlib import Path
from heretic.engineering_dataset import read, prepare, normalize


def export(source, output):
    manifest = json.loads((source / "manifest.json").read_text())
    partitions = {}
    for name in ("train", "validation"):
        path = source / (name + ".jsonl")
        rows = read(path)
        if hashlib.sha256(path.read_bytes()).hexdigest() != manifest[name]["sha256"] or len(rows) != manifest[name]["count"]:
            raise ValueError("Manifest mismatch: " + name)
        partitions[name] = rows
    train, val = partitions["train"], partitions["validation"]
    if not train or not val:
        raise ValueError("Empty partition")
    prepare(train + val)
    for key in ("prompt", "group"):
        if {normalize(r[key]) for r in train} & {normalize(r[key]) for r in val}:
            raise ValueError("Partition overlap: " + key)
    output.mkdir(parents=True, exist_ok=False)
    result = {}
    for name, rows in partitions.items():
        raw = "".join(json.dumps({"messages": [
            {"role": "user", "content": row["prompt"]},
            {"role": "assistant", "content": row["answer"]}
        ]}, ensure_ascii=False)+"\n" for row in rows).encode()
        (output / (name+".jsonl")).write_bytes(raw)
        result[name] = {"count": len(rows), "sha256": hashlib.sha256(raw).hexdigest()}
    (output / "manifest.json").write_text(json.dumps({"format": "chat-sft-v1", "source": manifest, "files": result}, indent=2))
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    print(json.dumps(export(args.source, args.output)))


if __name__ == "__main__":
    main()
