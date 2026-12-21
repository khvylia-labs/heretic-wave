# SPDX-License-Identifier: AGPL-3.0-or-later
"""Read-only local runtime monitoring API."""
import argparse
import json
import os
import sqlite3
from contextlib import closing
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path


def snapshot(path):
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True, timeout=5)) as db:
        counts = dict(db.execute("SELECT state,count(*) FROM jobs GROUP BY state"))
        jobs = [dict(id=i, state=s, payload=json.loads(p), created=c)
                for i,s,p,c in db.execute("SELECT id,state,payload,created FROM jobs ORDER BY created DESC,rowid DESC LIMIT 100")]
    return {"counts": counts, "jobs": jobs, "cpu_count": os.cpu_count(),
            "load_average": list(os.getloadavg()) if hasattr(os, "getloadavg") else None}


def handler(path):
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path not in ("/", "/api/status"):
                self.send_error(404)
                return
            try:
                data = snapshot(path)
                status = 200
            except (OSError, sqlite3.Error, ValueError):
                data = {"error": "Queue unavailable"}
                status = 503
            if self.path == "/":
                import html
                body = ("<!doctype html><meta charset=utf-8><meta name=viewport content='width=device-width,initial-scale=1'>"
                        "<meta http-equiv=refresh content=10><title>Wave Studio</title>"
                        "<style>body{font:16px system-ui;max-width:900px;margin:2rem auto;padding:1rem;background:#171717;color:#eee}pre{white-space:pre-wrap;overflow-wrap:anywhere}</style>"
                        "<h1>Wave Studio</h1><p>Read-only runtime monitor · refresh 10s</p><pre>"
                        + html.escape(json.dumps(data, indent=2)) + "</pre>").encode()
                mime = "text/html; charset=utf-8"
            else:
                body = json.dumps(data, allow_nan=False).encode()
                mime = "application/json"
            self.send_response(status)
            self.send_header("Content-Type", mime)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            self.wfile.write(body)
    return Handler


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--db", type=Path, required=True)
    p.add_argument("--port", type=int, default=8765)
    args = p.parse_args()
    with ThreadingHTTPServer(("127.0.0.1", args.port), handler(args.db)) as server:
        server.serve_forever()


if __name__ == "__main__":
    main()
