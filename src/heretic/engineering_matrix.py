# SPDX-License-Identifier: AGPL-3.0-or-later
"""Run explicit standard-model benchmark targets sequentially."""
import argparse
import hashlib
import json
import os
import statistics
from functools import partial
from pathlib import Path

from heretic.engineering_discovery import discover
from heretic.engineering_ollama import api, run
from heretic.engineering_eval import load_jsonl


def matrix(cases, inventory, names, repeat=1, seed=42, num_predict=1024, request=api):
    results = []
    for node in inventory["nodes"]:
        if node["status"] != "reachable":
            continue
        for model in node["models"]:
            if model["name"] not in names or "completion" not in model["capabilities"]:
                continue
            reports, errors = [], []
            for index in range(repeat):
                try:
                    report = run(cases, model["name"], seed,
                                 partial(request, host=node["host"]), num_predict=num_predict)
                    if report["digest"] != model["digest"]:
                        raise ValueError("Model changed since discovery")
                    reports.append(report)
                except (OSError, ValueError, KeyError, TypeError) as exc:
                    errors.append({"repeat": index + 1, "error_type": type(exc).__name__})
            scores = [r["evaluation"]["correct"] / len(cases) for r in reports]
            speeds = [m["tokens_per_second"] for r in reports for m in r["metrics"]
                      if m.get("tokens_per_second") is not None]
            results.append({"host": node["host"], "model": model["name"],
                            "digest": model["digest"], "reports": reports, "errors": errors,
                            "mean_full_score": statistics.mean(scores) if scores else None,
                            "median_tokens_per_second": statistics.median(speeds) if speeds else None})
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", type=Path, required=True)
    parser.add_argument("--model", action="append", required=True)
    parser.add_argument("--host", action="append")
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-predict", type=int, default=1024)
    args = parser.parse_args()
    if not 1 <= args.repeat <= 5 or not 1 <= args.num_predict <= 8192:
        parser.error("repeat must be 1–5 and num-predict 1–8192")
    before = hashlib.sha256(args.cases.read_bytes()).hexdigest()
    cases = load_jsonl(args.cases)
    if not cases or before != hashlib.sha256(args.cases.read_bytes()).hexdigest():
        parser.error("Empty or changed dataset")
    hosts = args.host or ["http://127.0.0.1:11434",
                          *os.environ.get("HERETIC_OLLAMA_HOSTS", "").split(","),
                          os.environ.get("OLLAMA_HOST", "")]
    inventory = discover(hosts)
    results = matrix(cases, inventory, set(args.model), args.repeat, args.seed, args.num_predict)
    print(json.dumps({"schema_version": 1, "dataset_sha256": before,
                      "requested_models": args.model, "repeat": args.repeat,
                      "seed": args.seed, "num_predict": args.num_predict,
                      "inventory": inventory, "results": results}, indent=2, allow_nan=False))
    if not results or any(r["errors"] for r in results):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
