# SPDX-License-Identifier: AGPL-3.0-or-later
"""Prepare reproducible engineering training experiment receipts offline."""
import argparse
import hashlib
import json
import platform
import re
from pathlib import Path
from heretic.engineering_dataset import read


def plan(dataset, model, revision, seed, epochs, rank):
    if not model.strip() or not re.fullmatch(r"[0-9a-f]{40}", revision):
        raise ValueError("Model and immutable 40-character revision required")
    if not 0 <= seed < 2**32 or not 1 <= epochs <= 10 or rank not in (4, 8, 16, 32):
        raise ValueError("Invalid experiment parameters")
    manifest = json.loads((dataset / "manifest.json").read_text())
    if manifest.get("format") != "chat-sft-v1":
        raise ValueError("Unsupported dataset format")
    files = {}
    for name in ("train", "validation"):
        path = dataset / (name + ".jsonl")
        rows = read(path)
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if not rows or manifest["files"][name] != {"count": len(rows), "sha256": digest}:
            raise ValueError("Dataset integrity failure: " + name)
        for row in rows:
            messages = row.get("messages", [])
            if len(messages) != 2 or [m.get("role") for m in messages] != ["user", "assistant"]:
                raise ValueError("Invalid message structure")
            if any(not isinstance(m.get("content"), str) or not m["content"].strip() for m in messages):
                raise ValueError("Empty message")
        files[name] = {"count": len(rows), "sha256": digest}
    config = {"schema_version": 1, "model": model, "revision": revision,
              "seed": seed, "epochs": epochs, "lora_rank": rank, "dataset": files}
    identity = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
    return {"experiment_id": identity, "config": config,
            "platform": platform.platform(), "status": "planned",
            "training_executed": False}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", type=Path, required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--revision", required=True)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--rank", type=int, default=8)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    receipt = plan(a.dataset, a.model, a.revision, a.seed, a.epochs, a.rank)
    with a.output.open("x", encoding="utf-8") as stream:
        json.dump(receipt, stream, indent=2)
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
