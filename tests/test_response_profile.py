# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026 Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr
from pathlib import Path
from unittest.mock import MagicMock, patch

from heretic.response_profile import chat, load_profile, main, transfer_profile

PROFILES = Path(__file__).resolve().parents[1] / "profiles"


class ResponseProfileTests(unittest.TestCase):
    def test_request_overrides_leave_saved_defaults_and_examples_intact(self) -> None:
        profile = load_profile(PROFILES / "editing.json")
        active = profile.with_overrides(
            language="English", tone=None, length="One line"
        )
        self.assertEqual(active.language, "English")
        self.assertEqual(active.length, "One line")
        self.assertEqual(active.tone, profile.tone)
        self.assertEqual(active.examples, [])
        self.assertEqual(profile.language, "Українська")
        self.assertTrue(profile.examples)

    def test_profiles_round_trip_and_existing_file_is_preserved(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            storage = Path(directory)
            for name in ("chat", "creative", "editing", "analysis"):
                with self.subTest(profile=name):
                    source = PROFILES / f"{name}.json"
                    local = storage / f"{name}-import.json"
                    exported = storage / f"{name}-export.json"
                    self.assertEqual(main(["import", str(source), str(local)]), 0)
                    self.assertEqual(main(["export", str(local), str(exported)]), 0)
                    self.assertEqual(load_profile(exported), load_profile(source))
                    original = local.read_bytes()
                    with self.assertRaises(FileExistsError):
                        transfer_profile(source, local)
                    self.assertEqual(local.read_bytes(), original)

            invalid = storage / "invalid.json"
            invalid.write_text('{"version":true,"language":"  "}', encoding="utf-8")
            destination = storage / "chat-import.json"
            original = destination.read_bytes()
            stderr = io.StringIO()
            with redirect_stderr(stderr):
                exit_code = main(["import", str(invalid), str(destination)])
            self.assertEqual(exit_code, 2)
            self.assertIn("version", stderr.getvalue())
            self.assertIn("language", stderr.getvalue())
            self.assertEqual(destination.read_bytes(), original)

    def test_chat_preserves_explicit_task_and_delegates_templates_to_ollama(
        self,
    ) -> None:
        profile = load_profile(PROFILES / "editing.json")
        connection = MagicMock()
        response = connection.getresponse.return_value.__enter__.return_value
        response.status = 200
        response.read.return_value = b'{"message":{"content":"A response."}}'
        with patch(
            "heretic.response_profile.HTTPConnection", return_value=connection
        ) as transport:
            for model in ("qwen3.5:4b-q4_K_M", "qwen3:8b"):
                prompt = "Answer in English. Return only JSON."
                self.assertEqual(
                    chat(profile, model, prompt, 11443, False), "A response."
                )
                method, path, body, _ = connection.request.call_args.args
                self.assertEqual((method, path), ("POST", "/api/chat"))
                payload = json.loads(body)
                self.assertEqual(payload["model"], model)
                self.assertEqual(
                    payload["messages"][1], {"role": "user", "content": prompt}
                )
                self.assertIn(
                    "explicit instructions", payload["messages"][0]["content"]
                )
                self.assertFalse(payload["think"])
                self.assertNotIn("template", payload)
            transport.assert_called_with("127.0.0.1", 11443, timeout=120)
