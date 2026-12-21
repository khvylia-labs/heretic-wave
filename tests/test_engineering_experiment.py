import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from heretic.engineering_experiment import plan


class ExperimentTests(unittest.TestCase):
    def test_integrity_and_identity(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            files = {}
            for name in ("train", "validation"):
                raw = (json.dumps({"messages": [{"role": "user", "content": name},
                       {"role": "assistant", "content": "Example"}]})+"\n").encode()
                (root / (name+".jsonl")).write_bytes(raw)
                files[name] = {"count": 1, "sha256": hashlib.sha256(raw).hexdigest()}
            (root / "manifest.json").write_text(json.dumps({"format": "chat-sft-v1", "files": files}))
            args = (root, "example/model", "a"*40, 42, 1, 8)
            first = plan(*args)
            self.assertEqual(first, plan(*args))
            self.assertFalse(first["training_executed"])
            self.assertNotEqual(first["experiment_id"], plan(root, "example/model", "a"*40, 43, 1, 8)["experiment_id"])
            (root / "train.jsonl").write_text("{}")
            with self.assertRaises(ValueError):
                plan(*args)
