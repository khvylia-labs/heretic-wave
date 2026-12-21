# SPDX-License-Identifier: AGPL-3.0-or-later
"""Evaluate constrained engineering questions against a local Ollama model."""
import argparse
import hashlib
import json
import platform
import time
from pathlib import Path
from urllib.request import Request, build_opener, ProxyHandler, HTTPRedirectHandler
from urllib.error import URLError

from heretic.engineering_eval import load_jsonl, evaluate


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


def api(path, payload=None):
    opener = build_opener(ProxyHandler({}), NoRedirect())
    data = None if payload is None else json.dumps(payload).encode()
    req = Request("http://127.0.0.1:11434/api/" + path, data=data,
                  headers={"Content-Type": "application/json"})
    with opener.open(req, timeout=120) as response:
        raw = response.read(4_000_001)
    if len(raw) > 4_000_000:
        raise ValueError("Oversized Ollama response")
    return json.loads(raw)


def run(cases, model, seed, request=api):
    tags = request("tags")
    matches = [m for m in tags["models"] if m["name"] == model]
    if len(matches) != 1 or not matches[0].get("digest"):
        raise ValueError("Use an installed model's exact name including tag")
    digest = matches[0]["digest"]
    answers, metrics = {}, []
    for key, case in cases.items():
        prompt = case.get("prompt")
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("Missing prompt: " + key)
        start = time.monotonic()
        try:
            result = request("generate", {
                "model": model, "prompt": prompt, "stream": False,
                "options": {"temperature": 0, "seed": seed, "num_predict": 128},
            })
            if result.get("done") is not True or not isinstance(result.get("response"), str):
                raise ValueError("Incomplete generation")
            count = result.get("eval_count", 0)
            duration = result.get("eval_duration", 0)
            answers[key] = {"response": result["response"]}
            metrics.append({"id": key, "wall_seconds": time.monotonic()-start,
                            "generated_tokens": count,
                            "tokens_per_second": count*1e9/duration if duration > 0 else None})
        except (URLError, TimeoutError, ValueError) as exc:
            metrics.append({"id": key, "error_type": type(exc).__name__})
    final_tags = request("tags")
    if not any(m["name"] == model and m.get("digest") == digest for m in final_tags["models"]):
        raise ValueError("Model identity changed during run")
    return {"model": model, "digest": digest, "seed": seed,
            "temperature": 0, "num_predict": 128,
            "ollama_version": request("version").get("version"),
            "platform": platform.platform(), "metrics": metrics,
            "evaluation": evaluate(cases, answers)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", type=Path, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    before = hashlib.sha256(args.cases.read_bytes()).hexdigest()
    cases = load_jsonl(args.cases)
    if before != hashlib.sha256(args.cases.read_bytes()).hexdigest():
        parser.error("Dataset changed while loading")
    report = run(cases, args.model, args.seed)
    report["dataset_sha256"] = before
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
