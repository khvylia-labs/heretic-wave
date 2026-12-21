# SPDX-License-Identifier: AGPL-3.0-or-later
"""Evaluate constrained engineering questions against a local Ollama model."""
import argparse
import hashlib
import json
import platform
import os
from functools import partial
from urllib.parse import urlsplit
import time
import sys
from pathlib import Path
from urllib.request import Request, build_opener, ProxyHandler, HTTPRedirectHandler
from urllib.error import URLError

from heretic.engineering_eval import load_jsonl, evaluate


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


def api(path, payload=None, *, host="http://127.0.0.1:11434", timeout=120):
    opener = build_opener(ProxyHandler({}), NoRedirect())
    data = None if payload is None else json.dumps(payload).encode()
    req = Request(host + "/api/" + path, data=data,
                  headers={"Content-Type": "application/json"})
    with opener.open(req, timeout=timeout) as response:
        raw = response.read(4_000_001)
    if len(raw) > 4_000_000:
        raise ValueError("Oversized Ollama response")
    return json.loads(raw)


def select_host(model, hosts, request=api):
    for raw in dict.fromkeys(hosts):
        host = raw.strip().rstrip("/")
        if not host:
            continue
        if "://" not in host:
            host = "http://" + host
        parsed = urlsplit(host)
        if (parsed.scheme not in {"http", "https"} or not parsed.hostname
                or parsed.username or parsed.password or parsed.path
                or parsed.query or parsed.fragment):
            raise ValueError("Invalid Ollama endpoint")
        try:
            tags = request("tags", host=host, timeout=3)
            if any(m.get("name") == model and m.get("digest")
                   for m in tags["models"]):
                return host
        except (OSError, ValueError, KeyError, TypeError):
            continue
    raise ValueError("No reachable Ollama endpoint has the requested model")


def run(cases, model, seed, request=api, num_predict=1024):
    tags = request("tags")
    matches = [m for m in tags["models"] if m["name"] == model]
    if len(matches) != 1 or not matches[0].get("digest"):
        raise ValueError("Use an installed model's exact name including tag")
    digest = matches[0]["digest"]
    answers, metrics, raw_responses = {}, [], {}
    for index, (key, case) in enumerate(cases.items(), 1):
        print(f'[{model}] {index}/{len(cases)} {key}', file=sys.stderr, flush=True)
        prompt = case.get("prompt")
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("Missing prompt: " + key)
        start = time.monotonic()
        try:
            result = request("generate", {
                "model": model, "prompt": prompt, "stream": False,
                "options": {"temperature": 0, "seed": seed, "num_predict": num_predict},
            })
            if result.get("done") is not True or not isinstance(result.get("response"), str):
                raise ValueError("Incomplete generation")
            raw_responses[key] = result["response"]
            count = result.get("eval_count", 0)
            duration = result.get("eval_duration", 0)
            truncated = result.get("done_reason") == "length"
            empty = not result["response"].strip()
            if not truncated and not empty:
                answers[key] = {"response": result["response"]}
            metrics.append({"id": key, "wall_seconds": time.monotonic()-start,
                            "generated_tokens": count,
                            "done_reason": result.get("done_reason"),
                            "truncated": truncated, "empty_response": empty,
                            "tokens_per_second": count*1e9/duration if duration > 0 else None})
        except (URLError, TimeoutError, ValueError) as exc:
            metrics.append({"id": key, "error_type": type(exc).__name__})
    final_tags = request("tags")
    if not any(m["name"] == model and m.get("digest") == digest for m in final_tags["models"]):
        raise ValueError("Model identity changed during run")
    return {"model": model, "digest": digest, "seed": seed,
            "temperature": 0, "num_predict": num_predict,
            "ollama_version": request("version").get("version"),
            "client_platform": platform.platform(), "metrics": metrics,
            "raw_responses": raw_responses,
            "evaluation": evaluate(cases, answers),
            "correct_fraction_all": evaluate(cases, answers)["correct"] / len(cases)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", type=Path, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-predict", type=int, default=1024)
    parser.add_argument("--host", action="append", help="Ordered endpoint; repeat for fallback")
    args = parser.parse_args()
    if not 1 <= args.num_predict <= 8192:
        parser.error("--num-predict must be between 1 and 8192")
    before = hashlib.sha256(args.cases.read_bytes()).hexdigest()
    cases = load_jsonl(args.cases)
    if before != hashlib.sha256(args.cases.read_bytes()).hexdigest():
        parser.error("Dataset changed while loading")
    hosts = args.host or ["http://127.0.0.1:11434",
                          *os.environ.get("HERETIC_OLLAMA_HOSTS", "").split(","),
                          os.environ.get("OLLAMA_HOST", "")]
    try:
        host = select_host(args.model, hosts)
    except ValueError as exc:
        parser.error(str(exc))
    report = run(cases, args.model, args.seed, partial(api, host=host), num_predict=args.num_predict)
    report["ollama_host"] = host
    report["dataset_sha256"] = before
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
