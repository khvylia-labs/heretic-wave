# SPDX-License-Identifier: AGPL-3.0-or-later
"""Local, content-addressed benchmark history."""
import argparse
import hashlib
import json
import sqlite3
from pathlib import Path
from contextlib import closing

MAX_BYTES = 32_000_000


def connect(path):
    db = sqlite3.connect(path, timeout=10)
    db.execute("PRAGMA journal_mode=WAL")
    db.execute("""CREATE TABLE IF NOT EXISTS reports (
        digest TEXT PRIMARY KEY, dataset TEXT NOT NULL,
        imported_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
        payload TEXT NOT NULL
    )""")
    return db


def ingest(db, path):
    with path.open("rb") as stream:
        raw = stream.read(MAX_BYTES + 1)
    if len(raw) > MAX_BYTES:
        raise ValueError("Report exceeds size limit")
    report = json.loads(raw)
    if not isinstance(report, dict) or report.get("schema_version") != 1:
        raise ValueError("Unsupported report")
    dataset = report.get("dataset_sha256")
    if not isinstance(dataset, str) or len(dataset) != 64 or any(c not in "0123456789abcdef" for c in dataset):
        raise ValueError("Invalid dataset digest")
    if not isinstance(report.get("results"), list):
        raise ValueError("Missing matrix results")
    payload = json.dumps(report, sort_keys=True, separators=(",", ":"), allow_nan=False)
    digest = hashlib.sha256(payload.encode()).hexdigest()
    with db:
        cursor = db.execute("INSERT OR IGNORE INTO reports(digest,dataset,payload) VALUES(?,?,?)",
                            (digest, dataset, payload))
    return digest, cursor.rowcount == 1


def history(db, limit=100):
    return [{"digest": digest, "dataset": dataset, "imported_at": stamp}
            for digest, dataset, stamp in db.execute(
                "SELECT digest,dataset,imported_at FROM reports ORDER BY imported_at DESC,digest LIMIT ?", (limit,))]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, required=True)
    commands = parser.add_subparsers(dest="command", required=True)
    imp = commands.add_parser("import")
    imp.add_argument("paths", type=Path, nargs="+")
    commands.add_parser("list")
    args = parser.parse_args()
    with closing(connect(args.db)) as db:
        if args.command == "import":
            for path in args.paths:
                digest, inserted = ingest(db, path)
                print(json.dumps({"digest": digest, "inserted": inserted}))
        else:
            print(json.dumps(history(db), indent=2))


if __name__ == "__main__":
    main()
