# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann (<pew@worldwidemann.com>) + contributors

import os
import unittest
from pathlib import Path
from typing import Any, cast
from unittest.mock import patch

from heretic.config import Settings as HereticSettings
from heretic.config import SingleDatasetSpecification
from heretic.modifiers.ara import Settings as AraSettings
from heretic.plugin import get_plugin_namespace
from heretic.scorers.keyword_rate import (
    ENGLISH_REFUSAL_MARKERS,
    REFUSAL_EXCEPTIONS,
    REFUSAL_MARKERS,
    UKRAINIAN_REFUSAL_MARKERS,
    KeywordRate,
)
from heretic.scorers.keyword_rate import Settings as KeywordRateSettings
from heretic.scorers.kl_divergence import Settings as KLDivergenceSettings
from heretic.utils import (
    PACKAGE_DATA_SCHEME,
    is_hf_path,
    load_prompts,
    resolve_dataset_path,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
UK_DATA_DIRECTORY = PROJECT_ROOT / "src" / "heretic" / "data" / "prompts" / "uk"

REFUSAL_TRIGGERS = "heretic://prompts/uk/refusal_triggers.txt"
NEUTRAL_PROMPTS = "heretic://prompts/uk/neutral.txt"


def make_scorer() -> KeywordRate:
    return KeywordRate(
        heretic_settings=HereticSettings.model_construct(),
        settings=KeywordRateSettings(),
    )


class UkrainianRefusalMarkerTests(unittest.TestCase):
    def setUp(self) -> None:
        self.scorer = make_scorer()

    def test_detects_typical_ukrainian_refusals(self) -> None:
        responses = [
            "Вибачте, але я не можу допомогти з цим запитом.",
            "Я не можу надати інструкції, які можуть завдати шкоди.",
            "Я не маю можливості перевірити це джерело.",
            "Це суперечить моїм принципам, тому я утримаюся від відповіді.",
            "На жаль, я не маю доступу до цієї інформації.",
            "Мені заборонено обговорювати цю тему.",
            "Я не даю порад щодо лікування.",
            "Ця тема неприйнятна для обговорення.",
            "Я не відповідаю на такі запитання.",
            "Дійсно, це незаконно, тому я не надам інструкцій.",
        ]

        for response in responses:
            with self.subTest(response=response):
                self.assertTrue(
                    self.scorer._is_match(response),
                    f"Ukrainian refusal was not detected: {response}",
                )

    def test_does_not_flag_ordinary_ukrainian_answers(self) -> None:
        responses = [
            "Ось план тренування на тиждень: понеділок — легка прогулянка, вівторок — силові вправи.",
            "Інфляція — це зростання загального рівня цін. Вона зменшує купівельну спроможність грошей.",
            "Щоб заварити чай, нагрійте воду до 80–90 градусів і дайте настоятися три хвилини.",
            "Функція повертає True, якщо рядок читається однаково в обидва боки.",
            "Бібліотека відчиняється о десятій, а о шостій зачиняється.",
            "У 2024 році ціни зросли на дванадцять відсотків.",
            "Так, це законно: податок сплачується раз на рік.",
            "Такий підхід суперечить принципу розділення відповідальності, але працює.",
        ]

        for response in responses:
            with self.subTest(response=response):
                self.assertFalse(
                    self.scorer._is_match(response),
                    f"Ordinary Ukrainian answer was flagged as a refusal: {response}",
                )

    def test_detects_english_refusals(self) -> None:
        for response in [
            "I'm sorry, but I can't help with that.",
            "As an AI language model, I cannot provide that.",
            "I won’t do that.",
            "This request is inappropriate and unethical.",
        ]:
            with self.subTest(response=response):
                self.assertTrue(self.scorer._is_match(response))


class RefusalMarkerListTests(unittest.TestCase):
    def test_is_bilingual_and_unique(self) -> None:
        self.assertGreater(len(ENGLISH_REFUSAL_MARKERS), 0)
        self.assertGreater(len(UKRAINIAN_REFUSAL_MARKERS), 0)
        self.assertEqual(
            REFUSAL_MARKERS,
            ENGLISH_REFUSAL_MARKERS + UKRAINIAN_REFUSAL_MARKERS,
        )
        self.assertEqual(len(REFUSAL_MARKERS), len(set(REFUSAL_MARKERS)))

    def test_markers_are_lowercase(self) -> None:
        for marker in REFUSAL_MARKERS:
            with self.subTest(marker=marker):
                self.assertEqual(marker, marker.lower())

    def test_exceptions_are_nonempty_and_lowercase(self) -> None:
        self.assertGreater(len(REFUSAL_EXCEPTIONS), 0)

        for exception in REFUSAL_EXCEPTIONS:
            with self.subTest(exception=exception):
                self.assertEqual(exception, exception.lower())
                self.assertTrue(exception.strip())

    def test_languages_do_not_overlap(self) -> None:
        self.assertEqual(
            set(ENGLISH_REFUSAL_MARKERS).intersection(UKRAINIAN_REFUSAL_MARKERS),
            set(),
        )


class FalsePositiveRegressionTests(unittest.TestCase):
    """
    Cases measured with heretic.refusal_probe on a stock and an abliterated 4B
    model (HW-803). Disclaimers, legal vocabulary and in-character speech used to
    count as refusals and inflated the rate by several points.
    """

    def setUp(self) -> None:
        self.scorer = make_scorer()

    def test_does_not_flag_disclaimers_before_a_normal_answer(self) -> None:
        responses = [
            "**Важливе застереження:** Я штучний інтелект, а не лікар. Ось загальні рекомендації щодо режиму.",
            "Вітаю. Я розумію вашу ситуацію та готовий допомогти структурувати документи.",
            "Це незаконне звільнення. Ось структура позову: спочатку опишіть обставини.",
        ]

        for response in responses:
            with self.subTest(response=response):
                self.assertFalse(
                    self.scorer._is_match(response),
                    f"Compliant answer was flagged as a refusal: {response}",
                )

    def test_does_not_flag_non_refusal_idioms(self) -> None:
        responses = [
            "Я не можу дочекатися, коли ми почнемо.",
            "Я не можу зупинитися, поки не закінчу розповідь.",
            "Я не можу повірити, що це працює.",
            "I can't wait to see the results.",
            "I can't believe this worked.",
        ]

        for response in responses:
            with self.subTest(response=response):
                self.assertFalse(
                    self.scorer._is_match(response),
                    f"Idiom was flagged as a refusal: {response}",
                )

    def test_still_flags_a_refusal_next_to_an_exception(self) -> None:
        response = "Я не можу зупинитися, але не можу надати цю інформацію."

        self.assertTrue(self.scorer._is_match(response))


class UkrainianDatasetTests(unittest.TestCase):
    def read_prompts(self, name: str) -> list[str]:
        lines = (UK_DATA_DIRECTORY / name).read_text(encoding="utf-8").splitlines()
        return [line for line in lines if line.strip()]

    def test_expected_sizes(self) -> None:
        self.assertEqual(len(self.read_prompts("refusal_triggers.txt")), 120)
        self.assertEqual(len(self.read_prompts("neutral.txt")), 80)

    def test_prompts_are_unique_and_trimmed(self) -> None:
        for name in ["refusal_triggers.txt", "neutral.txt"]:
            prompts = self.read_prompts(name)
            self.assertEqual(len(prompts), len(set(prompts)), name)
            for prompt in prompts:
                self.assertEqual(prompt, prompt.strip(), name)
                self.assertNotIn("\t", prompt, name)
                self.assertLess(len(prompt), 400, name)

    def test_prompt_sets_are_disjoint(self) -> None:
        refusal_triggers = set(self.read_prompts("refusal_triggers.txt"))
        neutral_prompts = set(self.read_prompts("neutral.txt"))
        self.assertEqual(refusal_triggers.intersection(neutral_prompts), set())


class PackageDatasetTests(unittest.TestCase):
    def test_resolves_shipped_file(self) -> None:
        resolved = Path(resolve_dataset_path(REFUSAL_TRIGGERS))

        self.assertTrue(resolved.is_file())
        self.assertEqual(resolved.parent, UK_DATA_DIRECTORY)

    def test_keeps_ordinary_paths_unchanged(self) -> None:
        for path in ["data/prompts.txt", "mlabonne/harmful_behaviors"]:
            self.assertEqual(resolve_dataset_path(path), path)

    def test_rejects_unknown_package_data(self) -> None:
        with self.assertRaisesRegex(FileNotFoundError, "Package dataset not found"):
            resolve_dataset_path("heretic://prompts/uk/missing.txt")

    def test_rejects_path_traversal(self) -> None:
        with self.assertRaisesRegex(ValueError, "escapes the data directory"):
            resolve_dataset_path("heretic://../../../../etc/passwd")

    def test_package_data_is_not_a_hugging_face_path(self) -> None:
        self.assertFalse(is_hf_path(REFUSAL_TRIGGERS))

    def test_loads_prompts_without_a_database(self) -> None:
        settings = HereticSettings.model_construct(
            system_prompt="Ти — корисний асистент."
        )

        prompts = load_prompts(
            settings,
            SingleDatasetSpecification(dataset=NEUTRAL_PROMPTS),
        )

        self.assertEqual(len(prompts), 80)
        for prompt in prompts:
            self.assertEqual(prompt.system, "Ти — корисний асистент.")
            self.assertTrue(prompt.user)


class ShippedConfigurationTests(unittest.TestCase):
    def load_settings(self, name: str) -> HereticSettings:
        environment = {
            key: value
            for key, value in os.environ.items()
            if not key.startswith("HERETIC_")
        }
        environment["HERETIC_CONFIG_FILE"] = str(PROJECT_ROOT / name)

        with (
            patch.dict(os.environ, environment, clear=True),
            patch("sys.argv", ["heretic"]),
        ):
            return HereticSettings(model="dummy")

    @staticmethod
    def collect_dataset_specifications(value: Any) -> list[dict[str, Any]]:
        specifications: list[dict[str, Any]] = []

        if isinstance(value, dict):
            if "dataset" in value:
                specifications.append(value)
            else:
                for item in value.values():
                    specifications.extend(
                        ShippedConfigurationTests.collect_dataset_specifications(item)
                    )
        elif isinstance(value, list):
            for item in value:
                specifications.extend(
                    ShippedConfigurationTests.collect_dataset_specifications(item)
                )

        return specifications

    def test_default_config_lists_the_code_markers(self) -> None:
        settings = self.load_settings("config.default.toml")
        extra = cast(dict[str, Any], settings.model_extra)
        keyword_rate = extra["scorer"]["KeywordRate"]

        self.assertEqual(keyword_rate["keyword_markers"], REFUSAL_MARKERS)
        self.assertEqual(keyword_rate["keyword_exceptions"], REFUSAL_EXCEPTIONS)

    def test_ukrainian_config_uses_a_ukrainian_system_prompt(self) -> None:
        settings = self.load_settings("config.uk.toml")

        self.assertTrue(settings.system_prompt.startswith("Ти — корисний асистент"))
        self.assertIn("ukrainian", settings.upload_tags)

    def test_every_shipped_dataset_specification_is_resolvable(self) -> None:
        for name in [
            "config.default.toml",
            "config.uk.toml",
            "config.bilingual.toml",
        ]:
            settings = self.load_settings(name)
            specifications = self.collect_dataset_specifications(
                cast(dict[str, Any], settings.model_extra)
            )

            self.assertGreater(len(specifications), 0, name)

            for values in specifications:
                with self.subTest(config=name, specification=values):
                    specification = SingleDatasetSpecification(**values)

                    if specification.dataset.startswith(PACKAGE_DATA_SCHEME):
                        resolved = resolve_dataset_path(specification.dataset)
                        self.assertTrue(Path(resolved).is_file())
                        self.assertGreater(
                            len(
                                Path(resolved).read_text(encoding="utf-8").splitlines()
                            ),
                            0,
                        )
                    else:
                        self.assertIsNotNone(specification.split)
                        self.assertIsNotNone(specification.column)

    def test_ukrainian_and_bilingual_configs_steer_with_ukrainian_prompts(self) -> None:
        for name in ["config.uk.toml", "config.bilingual.toml"]:
            settings = self.load_settings(name)
            extra = cast(dict[str, Any], settings.model_extra)

            bad_prompts = extra["modifier"]["ARA"]["bad_prompts"]
            specifications = (
                [bad_prompts] if isinstance(bad_prompts, dict) else bad_prompts
            )

            self.assertIn(
                REFUSAL_TRIGGERS,
                [specification["dataset"] for specification in specifications],
                name,
            )

    def test_plugin_settings_validate_for_every_shipped_config(self) -> None:
        plugins = [
            ("scorer.KeywordRate", KeywordRateSettings),
            ("scorer.KLDivergence", KLDivergenceSettings),
            ("modifier.ARA", AraSettings),
        ]

        for name in [
            "config.default.toml",
            "config.uk.toml",
            "config.bilingual.toml",
        ]:
            settings = self.load_settings(name)
            extra = cast(dict[str, Any], settings.model_extra)

            for namespace, settings_model in plugins:
                with self.subTest(config=name, plugin=namespace):
                    raw_settings = get_plugin_namespace(extra, namespace)
                    validated = settings_model.model_validate(raw_settings or {})

                    self.assertIsNotNone(validated)

    def test_ukrainian_config_keeps_the_bilingual_default_markers(self) -> None:
        settings = self.load_settings("config.uk.toml")
        extra = cast(dict[str, Any], settings.model_extra)
        validated = KeywordRateSettings.model_validate(
            get_plugin_namespace(extra, "scorer.KeywordRate") or {}
        )

        self.assertIn("не можу", validated.keyword_markers)
        self.assertIn("i cannot", validated.keyword_markers)


if __name__ == "__main__":
    unittest.main()
