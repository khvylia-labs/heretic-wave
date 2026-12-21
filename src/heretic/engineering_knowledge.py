# SPDX-License-Identifier: AGPL-3.0-or-later
"""Explicit local text ingestion and lexical retrieval."""
import argparse
import hashlib
import json
import re
import sqlite3
from contextlib import closing
from pathlib import Path


def connect(path):
    db = sqlite3.connect(path)
    db.execute("CREATE VIRTUAL TABLE IF NOT EXISTS passages USING fts5(digest UNINDEXED, source UNINDEXED, ordinal UNINDEXED, body)")
    return db


def ingest(db, path):
    if path.suffix.lower() not in {".txt", ".md"}:
        raise ValueError("Only text and Markdown are supported")
    with path.open("rb") as stream:
        raw = stream.read(2_000_001)
    if len(raw) > 2_000_000:
        raise ValueError("Document too large")
    body = raw.decode("utf-8")
    digest = hashlib.sha256(raw).hexdigest()
    with db:
        db.execute("BEGIN IMMEDIATE")
        if db.execute("SELECT 1 FROM passages WHERE digest=? LIMIT 1", (digest,)).fetchone():
            return 0
        chunks = [body[i:i+1600] for i in range(0, len(body), 1400)]
        db.executemany("INSERT INTO passages VALUES(?,?,?,?)",
                       [(digest, path.name, i, chunk) for i, chunk in enumerate(chunks)])
    return len(chunks)


def search(db, query, limit=5):
    terms = re.findall(r"\w+", query)[:20]
    if not terms or not 1 <= limit <= 20:
        raise ValueError("Invalid query or limit")
    expression = " OR ".join('"' + term + '"' for term in terms)
    return [dict(digest=d, source=s, ordinal=i, text=b)
            for d,s,i,b in db.execute(
                "SELECT digest,source,ordinal,body FROM passages WHERE passages MATCH ? ORDER BY bm25(passages),digest,ordinal LIMIT ?",
                (expression, limit))]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--db", type=Path, required=True)
    sub = p.add_subparsers(dest="command", required=True)
    add = sub.add_parser("import")
    add.add_argument("paths", type=Path, nargs="+")
    find = sub.add_parser("search")
    find.add_argument("query")
    args = p.parse_args()
    with closing(connect(args.db)) as db:
        if args.command == "import":
            for path in args.paths:
                print(json.dumps({"source": path.name, "inserted": ingest(db, path)}))
        else:
            print(json.dumps(search(db, args.query), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
