import tempfile
import unittest
from pathlib import Path
from contextlib import closing
from heretic.engineering_knowledge import connect, ingest, search


class KnowledgeTests(unittest.TestCase):
    def test_import_search(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            doc = root / "notes.md"
            doc.write_text("A matrix determinant is a scalar.", encoding="utf-8")
            with closing(connect(root / "knowledge.db")) as db:
                self.assertEqual(ingest(db, doc), 1)
                self.assertEqual(ingest(db, doc), 0)
                self.assertEqual(search(db, "determinant")[0]["source"], "notes.md")
                self.assertEqual(search(db, "banana"), [])
                with self.assertRaises(ValueError):
                    search(db, "")
