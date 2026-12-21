# SPDX-License-Identifier: AGPL-3.0-or-later
"""Durable local queue for explicitly selected benchmark jobs."""
import json
import sqlite3
import uuid
from contextlib import closing
from pathlib import Path
import argparse


def connect(path):
    db = sqlite3.connect(path, timeout=10)
    db.execute("PRAGMA journal_mode=WAL")
    db.execute("""CREATE TABLE IF NOT EXISTS jobs (
        id TEXT PRIMARY KEY, payload TEXT NOT NULL,
        state TEXT NOT NULL CHECK(state IN ('queued','running','done','failed')),
        created TEXT DEFAULT CURRENT_TIMESTAMP, result TEXT
    )""")
    return db


def enqueue(db, dataset, model, host):
    if not all(isinstance(v, str) and v.strip() for v in (dataset, model, host)):
        raise ValueError("Missing job fields")
    job = uuid.uuid4().hex
    with db:
        db.execute("INSERT INTO jobs(id,payload,state) VALUES(?,?,'queued')",
                   (job, json.dumps(dict(dataset=dataset, model=model, host=host))))
    return job


def claim(db):
    db.execute("BEGIN IMMEDIATE")
    try:
        row = db.execute("SELECT id,payload FROM jobs WHERE state='queued' ORDER BY created,rowid LIMIT 1").fetchone()
        if row:
            db.execute("UPDATE jobs SET state='running' WHERE id=?", (row[0],))
        db.commit()
    except BaseException:
        db.rollback()
        raise
    return (row[0], json.loads(row[1])) if row else None


def finish(db, job, success, result):
    with db:
        cursor = db.execute("UPDATE jobs SET state=?,result=? WHERE id=? AND state='running'",
                            ("done" if success else "failed", json.dumps(result, allow_nan=False), job))
        if cursor.rowcount != 1:
            raise ValueError("Job is not running")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--db", type=Path, required=True)
    sub = p.add_subparsers(dest="command", required=True)
    add = sub.add_parser("enqueue")
    for field in ("dataset", "model", "host"):
        add.add_argument("--"+field, required=True)
    sub.add_parser("list")
    args = p.parse_args()
    with closing(connect(args.db)) as db:
        if args.command == "enqueue":
            print(enqueue(db, args.dataset, args.model, args.host))
        else:
            print(json.dumps([dict(id=i, state=s, payload=json.loads(v)) for i,s,v in
                db.execute("SELECT id,state,payload FROM jobs ORDER BY created,rowid")], indent=2))


if __name__ == "__main__":
    main()
