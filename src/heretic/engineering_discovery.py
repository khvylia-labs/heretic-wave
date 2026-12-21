# SPDX-License-Identifier: AGPL-3.0-or-later
"""Read-only inventory of explicitly configured Ollama nodes."""
import argparse
import json
import os
from urllib.parse import urlsplit

from heretic.engineering_ollama import api


def discover(hosts, request=api):
    nodes, groups = [], {}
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
            raise ValueError("Invalid endpoint")
        try:
            tags = request("tags", host=host, timeout=3)
            version = request("version", host=host, timeout=3)
            models = []
            for model in tags["models"]:
                name, digest = model.get("name"), model.get("digest")
                if not isinstance(name, str) or not isinstance(digest, str):
                    continue
                capabilities = model.get("capabilities", [])
                entry = {"name": name, "digest": digest,
                         "size": model.get("size"), "capabilities": capabilities}
                models.append(entry)
                groups.setdefault(digest, []).append({"host": host, "name": name})
            nodes.append({"host": host, "status": "reachable",
                          "version": version.get("version"), "models": models})
        except (OSError, ValueError, KeyError, TypeError) as exc:
            nodes.append({"host": host, "status": "unavailable",
                          "error_type": type(exc).__name__})
    return {"schema_version": 1, "nodes": nodes,
            "shared_models": [{"digest": digest, "locations": locations}
                              for digest, locations in sorted(groups.items())
                              if len({x["host"] for x in locations}) > 1]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", action="append")
    args = parser.parse_args()
    hosts = args.host or ["http://127.0.0.1:11434",
                          *os.environ.get("HERETIC_OLLAMA_HOSTS", "").split(","),
                          os.environ.get("OLLAMA_HOST", "")]
    print(json.dumps(discover(hosts), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
