# SPDX-License-Identifier: AGPL-3.0-or-later
"""Persist local grounded question-answer exchanges."""
import argparse
import json
import sqlite3
from contextlib import closing
from functools import partial
from pathlib import Path
from heretic.engineering_agent import ask
from heretic.engineering_knowledge import connect
from heretic.engineering_ollama import api, select_host


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--db", type=Path, required=True)
    p.add_argument("--knowledge", type=Path, required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--host", default="http://127.0.0.1:11434")
    p.add_argument("--session", default="default")
    p.add_argument("--rag", action="store_true", help="Use document retrieval for every question")
    args = p.parse_args()
    host = select_host(args.model, [args.host])
    with closing(sqlite3.connect(args.db)) as db, closing(connect(args.knowledge)) as knowledge:
        db.execute("""CREATE TABLE IF NOT EXISTS exchanges (
            id INTEGER PRIMARY KEY, session TEXT, model TEXT, host TEXT,
            question TEXT, response TEXT, created TEXT DEFAULT CURRENT_TIMESTAMP
        )""")
        for question, raw in db.execute(
            "SELECT question,response FROM exchanges WHERE session=? ORDER BY id DESC LIMIT 5",
            (args.session,)).fetchall()[::-1]:
            print("Q:", question, "\nA:", str(json.loads(raw).get("answer")).encode("utf-8", errors="replace").decode("utf-8"))
        while True:
            try:
                question = input("Wave> ").strip()
                question = question.encode("utf-8", "surrogateescape").decode("utf-8", "replace")
            except (EOFError, KeyboardInterrupt):
                break
            if question in {"/exit", "/quit", ":q"}:
                break
            if not question:
                continue
            try:
                question.encode("utf-8")
            except UnicodeEncodeError:
                print("Invalid terminal encoding; use UTF-8 and retry.")
                continue
            try:
                if args.rag or question.startswith("/rag "):
                    result = ask(knowledge, question.removeprefix("/rag "), args.model, partial(api, host=host))
                else:
                    messages = []
                    rows = db.execute("SELECT question,response FROM exchanges WHERE session=? AND model=? ORDER BY id DESC LIMIT 4", (args.session,args.model)).fetchall()
                    for previous, raw in reversed(rows):
                        record = json.loads(raw)
                        if record.get("mode") == "chat" and record.get("answer"):
                            messages.extend([{"role":"user","content":previous[:4000]}, {"role":"assistant","content":record["answer"][:4000]}])
                    messages.append({"role":"user","content":question})
                    reply = api("chat", {"model":args.model,"messages":messages,"stream":False,"think":False,"options":{"temperature":0.4,"num_predict":4096,"repeat_penalty":1.1}}, host=host)
                    answer = reply.get("message", {}).get("content")
                    if reply.get("done") is not True or not isinstance(answer,str):
                        raise ValueError("Incomplete chat response")
                    if not answer.strip():
                        print("Empty model answer; done_reason:", reply.get("done_reason"), "generated tokens:", reply.get("eval_count"))
                        continue
                    result = {"answer":answer,"sources":[],"mode":"chat","status":"truncated" if reply.get("done_reason")=="length" else "generated"}
            except (ValueError, OSError) as exc:
                print("Request failed:", type(exc).__name__, str(exc))
                continue
            with db:
                db.execute("INSERT INTO exchanges(session,model,host,question,response) VALUES(?,?,?,?,?)",
                           (args.session,args.model,host,question,json.dumps(result,ensure_ascii=True)))
            print((result.get("answer") or "No matching document sources (RAG)").encode("utf-8", errors="replace").decode("utf-8"))
            for source in result["sources"]:
                print("Source:", source["source"], source["ordinal"])


if __name__ == "__main__":
    main()
