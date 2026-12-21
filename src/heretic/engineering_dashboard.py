# SPDX-License-Identifier: AGPL-3.0-or-later
"""Build a static, offline dashboard from saved benchmark matrix reports."""
import argparse
import hashlib
import html
import json
import math
from pathlib import Path

MAX_BYTES = 32_000_000


def collect(directory):
    rows, errors, seen = [], [], set()
    for path in sorted(directory.glob("*.json")):
        try:
            with path.open("rb") as stream:
                raw = stream.read(MAX_BYTES + 1)
            if len(raw) > MAX_BYTES:
                raise ValueError("Report too large")
            digest = hashlib.sha256(raw).hexdigest()
            if digest in seen:
                continue
            report = json.loads(raw)
            if report["schema_version"] != 1 or not isinstance(report["results"], list):
                raise ValueError("Unsupported matrix report")
            batch = []
            for item in report["results"]:
                score = item["mean_full_score"]
                speed = item["median_tokens_per_second"]
                for value in (score, speed):
                    if value is not None and (not isinstance(value, (int, float)) or not math.isfinite(value)):
                        raise ValueError("Invalid metric")
                if score is not None and not 0 <= score <= 1:
                    raise ValueError("Invalid score")
                batch.append([path.name, report["dataset_sha256"], item["host"],
                              item["model"], item["digest"], report["seed"],
                              report["num_predict"], len(item["reports"]),
                              score, speed, len(item["errors"])])
            rows.extend(batch)
            seen.add(digest)
        except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
            errors.append([path.name, type(exc).__name__])
    return rows, errors


def render(rows, errors):
    def cell(value):
        return html.escape("—" if value is None else str(value))
    headers = ["Report", "Dataset SHA-256", "Node", "Model", "Model digest",
               "Seed", "Token budget", "Runs", "Full score", "Median tok/s", "Errors"]
    body = []
    for row in rows:
        values = list(row)
        values[8] = None if row[8] is None else f"{row[8]:.1%}"
        values[9] = None if row[9] is None else f"{row[9]:.2f}"
        body.append("<tr>" + "".join("<td>"+cell(v)+"</td>" for v in values) + "</tr>")
    return ("<!doctype html><html lang='en'><meta charset='utf-8'>"
            "<meta name='viewport' content='width=device-width, initial-scale=1'>"
            "<title>Wave Engineering Lab</title><style>"
            "body{font:15px system-ui;margin:32px;background:#151719;color:#eee}"
            "table{border-collapse:collapse;width:100%}td,th{padding:12px;text-align:left;"
            "border-bottom:1px solid #444;overflow-wrap:anywhere}th{background:#26292d}"
            ".scroll{overflow:auto}td:nth-child(2),td:nth-child(5){max-width:180px}"
            "</style><h1>Wave Engineering Lab</h1>"
            "<p>Compare only matching datasets, budgets and model identities. "
            "Scores include missing answers. Reports are locally supplied, not independently verified.</p>"
            "<div class='scroll'><table><thead><tr>" +
            "".join("<th>"+cell(h)+"</th>" for h in headers) +
            "</tr></thead><tbody>"+"".join(body)+"</tbody></table></div>"
            "<h2>Unreadable reports</h2><ul>"+
            "".join("<li>"+cell(p)+": "+cell(e)+"</li>" for p,e in errors)+
            "</ul></html>")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--history", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not args.history.is_dir():
        parser.error("History directory does not exist")
    if args.output.suffix.lower() != ".html":
        parser.error("Output must be HTML")
    rows, errors = collect(args.history)
    args.output.write_text(render(rows, errors), encoding="utf-8")
    print(f"Dashboard: {len(rows)} rows, {len(errors)} unreadable reports")


if __name__ == "__main__":
    main()
