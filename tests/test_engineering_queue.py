import tempfile
import unittest
from pathlib import Path
from contextlib import closing
from heretic.engineering_queue import connect, enqueue, claim, finish


class QueueTests(unittest.TestCase):
    def test_claim_and_finish(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "jobs.db"
            with closing(connect(path)) as a, closing(connect(path)) as b:
                job = enqueue(a, "cases.jsonl", "model:tag", "http://localhost:11434")
                self.assertEqual(claim(a)[0], job)
                self.assertIsNone(claim(b))
                finish(b, job, True, {"score": 1})
                self.assertEqual(a.execute("SELECT state FROM jobs").fetchone()[0], "done")
                with self.assertRaises(ValueError):
                    finish(a, job, False, {})

    def test_reopen(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "jobs.db"
            with closing(connect(path)) as db:
                job = enqueue(db, "cases.jsonl", "model:tag", "http://localhost:11434")
            with closing(connect(path)) as db:
                self.assertEqual(claim(db)[0], job)
