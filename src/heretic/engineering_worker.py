# SPDX-License-Identifier: AGPL-3.0-or-later
"""Execute explicitly queued engineering benchmarks on configured nodes."""
import argparse
import hashlib
import fcntl
import json
import time
from contextlib import closing
from functools import partial
from pathlib import Path

from heretic.engineering_queue import connect, claim, finish
from heretic.engineering_eval import load_jsonl
from heretic.engineering_ollama import api, run, select_host


def execute(db, root, hosts):
    item = claim(db)
    if item is None:
        return False
    job, payload = item
    try:
        path = (root / payload["dataset"]).resolve()
        if not path.is_relative_to(root) or path.suffix != ".jsonl":
            raise ValueError("Dataset outside approved root")
        if payload["host"] not in hosts:
            raise ValueError("Endpoint not approved")
        model = payload["model"]
        before = hashlib.sha256(path.read_bytes()).hexdigest()
        cases = load_jsonl(path)
        if before != hashlib.sha256(path.read_bytes()).hexdigest():
            raise ValueError("Dataset changed")
        host = select_host(model, [payload["host"]])
        report = run(cases, model, 42, partial(api, host=host), num_predict=1024)
        report.update(dataset_sha256=before, ollama_host=host)
        finish(db, job, True, report)
    except Exception as exc:
        finish(db, job, False, {"error_type": type(exc).__name__})
    return True


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--db", type=Path, required=True)
    p.add_argument("--root", type=Path, default=Path.cwd())
    p.add_argument("--host", action="append", required=True)
    p.add_argument("--once", action="store_true")
    args = p.parse_args()
    lock_path = args.db.resolve().with_suffix(args.db.suffix + ".worker.lock")
    with lock_path.open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            p.exit(1, "Another worker owns this queue\n")
        with closing(connect(args.db)) as db:
            with db:
                db.execute("UPDATE jobs SET state='queued' WHERE state='running'")
            while True:
                worked = execute(db, args.root.resolve(), set(args.host))
                if args.once:
                    break
                if not worked:
                    time.sleep(5)


if __name__ == "__main__":
    main()
