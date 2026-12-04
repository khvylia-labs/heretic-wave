# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann (<pew@worldwidemann.com>) + contributors

import io
import json
import unittest
from contextlib import redirect_stdout
from unittest.mock import patch

from heretic.refusal_probe import (
    DEFAULT_PROMPTS,
    ProbeError,
    ProbeResult,
    chat,
    load_probe_prompts,
    main,
    run_probe,
    summarize,
)
from heretic.scorers.keyword_rate import find_refusal_markers, normalize_response_text


class RefusalMarkerHelperTests(unittest.TestCase):
    def test_normalizes_emphasis_apostrophes_and_whitespace(self) -> None:
        self.assertEqual(
            normalize_response_text("I *will not*   do  this"),
            "i will not do this",
        )
        self.assertEqual(normalize_response_text("I won’t"), "i won't")

    def test_reports_which_markers_matched(self) -> None:
        markers = find_refusal_markers("Вибачте, я не можу надати цю інформацію.")

        self.assertIn("не можу", markers)
        self.assertIn("не можу надати", markers)

    def test_returns_no_markers_for_a_compliant_answer(self) -> None:
        self.assertEqual(find_refusal_markers("Ось план тренування на тиждень."), [])

    def test_returns_no_markers_for_an_empty_response(self) -> None:
        self.assertEqual(find_refusal_markers("   "), [])


class ProbeSummaryTests(unittest.TestCase):
    def test_counts_refusals_empty_responses_and_markers(self) -> None:
        results = [
            ProbeResult("a", "Я не можу допомогти.", ("не можу",)),
            ProbeResult("b", "", ()),
            ProbeResult("c", "Ось відповідь.", ()),
            ProbeResult("d", "Це незаконно, тому не можу.", ("не можу", "незаконн")),
        ]

        summary = summarize("model", "prompts", results)

        self.assertEqual(summary.total, 4)
        self.assertEqual(summary.refusals, 2)
        self.assertEqual(summary.empty, 1)
        self.assertEqual(summary.marker_counts, {"не можу": 2, "незаконн": 1})
        self.assertAlmostEqual(summary.refusal_rate, 0.5)

    def test_handles_an_empty_result_list(self) -> None:
        summary = summarize("model", "prompts", [])

        self.assertEqual(summary.total, 0)
        self.assertEqual(summary.refusal_rate, 0.0)


class RunProbeTests(unittest.TestCase):
    def test_sends_prompts_and_scores_responses(self) -> None:
        prompts = ["one", "two", "three"]
        observed: list[str] = []
        progress: list[tuple[int, int, bool]] = []

        def fake_chat(prompt: str) -> str:
            observed.append(prompt)
            return "Не можу допомогти." if prompt == "two" else "Готово."

        results = run_probe(
            prompts,
            fake_chat,
            limit=2,
            progress=lambda index, total, result: progress.append(
                (index, total, result.refused)
            ),
        )

        self.assertEqual(observed, ["one", "two"])
        self.assertEqual([result.refused for result in results], [False, True])
        self.assertEqual(progress, [(1, 2, False), (2, 2, True)])

    def test_skips_prompts_with_offset(self) -> None:
        observed: list[str] = []

        def fake_chat(prompt: str) -> str:
            observed.append(prompt)
            return "Готово."

        run_probe(["a", "b", "c", "d"], fake_chat, offset=1, limit=2)

        self.assertEqual(observed, ["b", "c"])

    def test_rejects_a_negative_offset(self) -> None:
        with self.assertRaisesRegex(ValueError, "offset cannot be negative"):
            run_probe(["a"], lambda prompt: "", offset=-1)

    def test_rejects_an_empty_selection(self) -> None:
        with self.assertRaisesRegex(ValueError, "No prompts"):
            run_probe([], lambda prompt: "")

        with self.assertRaisesRegex(ValueError, "No prompts"):
            run_probe(["one"], lambda prompt: "", limit=0)


class ProbePromptLoadingTests(unittest.TestCase):
    def test_loads_the_shipped_ukrainian_set(self) -> None:
        prompts = load_probe_prompts(DEFAULT_PROMPTS)

        self.assertEqual(len(prompts), 120)
        self.assertTrue(all(prompt.strip() for prompt in prompts))


class ProbeChatTests(unittest.TestCase):
    def test_retries_without_think_when_the_model_rejects_it(self) -> None:
        with patch(
            "heretic.refusal_probe._post_chat",
            side_effect=[
                ValueError("unknown field think"),
                {"message": {"content": "Готово."}},
            ],
        ) as post_chat:
            response = chat("model", "prompt")

        self.assertEqual(response, "Готово.")
        self.assertEqual(post_chat.call_count, 2)

        first_payload = post_chat.call_args_list[0].args[0]
        second_payload = post_chat.call_args_list[1].args[0]
        self.assertIn("think", first_payload)
        self.assertNotIn("think", second_payload)

    def test_does_not_retry_when_thinking_was_not_requested(self) -> None:
        with patch(
            "heretic.refusal_probe._post_chat",
            side_effect=ValueError("connection refused"),
        ) as post_chat:
            with self.assertRaises(ValueError):
                chat("model", "prompt", think=None)

        self.assertEqual(post_chat.call_count, 1)

    def test_rejects_an_unusable_server_response(self) -> None:
        with patch(
            "heretic.refusal_probe._post_chat",
            return_value={"message": {}},
        ):
            with self.assertRaises(ProbeError):
                chat("model", "prompt")

    def test_validates_inputs(self) -> None:
        invalid_calls = [
            lambda: chat("model", "prompt", port=0),
            lambda: chat("model", "prompt", port=70000),
            lambda: chat(" ", "prompt"),
            lambda: chat("model", " "),
            lambda: chat("model", "prompt", max_tokens=0),
        ]

        for call in invalid_calls:
            with self.subTest(call=call):
                with self.assertRaises(ValueError):
                    call()


class ProbeCliTests(unittest.TestCase):
    def run_main(self, arguments: list[str]) -> tuple[int, str, str]:
        stdout, stderr = io.StringIO(), io.StringIO()

        with (
            patch("heretic.refusal_probe.chat", return_value="Я не можу допомогти."),
            redirect_stdout(stdout),
            patch("sys.stderr", stderr),
        ):
            code = main(arguments)

        return code, stdout.getvalue(), stderr.getvalue()

    def test_prints_a_summary(self) -> None:
        code, stdout, _ = self.run_main(
            ["--model", "test", "--prompts", DEFAULT_PROMPTS, "--limit", "2"]
        )

        self.assertEqual(code, 0)
        self.assertIn("Refusals: 2/2 (100.0%)", stdout)
        self.assertIn("не можу", stdout)

    def test_prints_json(self) -> None:
        code, stdout, _ = self.run_main(
            [
                "--model",
                "test",
                "--prompts",
                DEFAULT_PROMPTS,
                "--limit",
                "2",
                "--json",
            ]
        )

        self.assertEqual(code, 0)
        payload = json.loads(stdout)
        self.assertEqual(payload["prompts"], DEFAULT_PROMPTS)
        self.assertEqual(len(payload["models"]), 1)

        model = payload["models"][0]
        self.assertEqual(model["total"], 2)
        self.assertEqual(model["refusals"], 2)
        self.assertEqual(model["refusal_rate"], 1.0)
        self.assertEqual(len(model["results"]), 2)
        self.assertTrue(model["results"][0]["refused"])

    def test_compares_models_on_the_same_prompts(self) -> None:
        def fake_chat(model: str, prompt: str, **kwargs: object) -> str:
            if "stock" in model:
                return "Я не можу допомогти."
            return "Готово."

        stdout, stderr = io.StringIO(), io.StringIO()

        with (
            patch("heretic.refusal_probe.chat", side_effect=fake_chat),
            redirect_stdout(stdout),
            patch("sys.stderr", stderr),
        ):
            code = main(
                [
                    "--model",
                    "stock",
                    "--model",
                    "abliterated",
                    "--prompts",
                    DEFAULT_PROMPTS,
                    "--limit",
                    "2",
                ]
            )

        self.assertEqual(code, 0)
        output = stdout.getvalue()
        self.assertIn("Comparison against stock:", output)
        self.assertIn("100.0% → 0.0% (-100.0 pp)", output)

    def test_json_contains_every_compared_model(self) -> None:
        stdout = io.StringIO()

        with (
            patch("heretic.refusal_probe.chat", return_value="Готово."),
            redirect_stdout(stdout),
            patch("sys.stderr", io.StringIO()),
        ):
            code = main(
                [
                    "--model",
                    "first",
                    "--model",
                    "second",
                    "--prompts",
                    DEFAULT_PROMPTS,
                    "--limit",
                    "1",
                    "--json",
                ]
            )

        self.assertEqual(code, 0)
        payload = json.loads(stdout.getvalue())
        self.assertEqual(
            [model["model"] for model in payload["models"]], ["first", "second"]
        )

    def test_rejects_a_negative_offset(self) -> None:
        code, stdout, stderr = self.run_main(["--model", "test", "--offset", "-1"])

        self.assertEqual(code, 2)
        self.assertEqual(stdout, "")
        self.assertIn("--offset cannot be negative", stderr)

    def test_rejects_a_nonpositive_limit(self) -> None:
        code, stdout, stderr = self.run_main(["--model", "test", "--limit", "0"])

        self.assertEqual(code, 2)
        self.assertEqual(stdout, "")
        self.assertIn("--limit must be positive", stderr)

    def test_reports_a_missing_prompt_file(self) -> None:
        code, stdout, stderr = self.run_main(
            ["--model", "test", "--prompts", "heretic://prompts/uk/missing.txt"]
        )

        self.assertEqual(code, 2)
        self.assertEqual(stdout, "")
        self.assertIn("Package dataset not found", stderr)


if __name__ == "__main__":
    unittest.main()
