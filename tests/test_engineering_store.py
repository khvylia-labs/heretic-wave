import json
import tempfile
import unittest
from contextlib import closing
from pathlib import Path

from heretic.engineering_store import connect, ingest, history


class StoreTests(unittest.TestCase):
    def test_deduplication_and_reopen(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            report = root / "report.json"
            payload = {"schema_version": 1, "dataset_sha256": "a" * 64, "results": []}
            report.write_text(json.dumps(payload))
            with closing(connect(root / "history.db")) as db:
                digest, inserted = ingest(db, report)
                self.assertTrue(inserted)
                report.write_text(json.dumps(payload, indent=2))
                self.assertEqual(ingest(db, report), (digest, False))
            with closing(connect(root / "history.db")) as db:
                self.assertEqual(len(history(db)), 1)
                self.assertEqual(history(db)[0]["digest"], digest)

    def test_invalid_report(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            report = root / "bad.json"
            report.write_text("{}")
            with closing(connect(root / "history.db")) as db:
                with self.assertRaises(ValueError):
                    ingest(db, report)
                self.assertEqual(history(db), [])
