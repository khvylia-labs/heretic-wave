# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

import tempfile
import unittest
from pathlib import Path

import optuna
from optuna.storages import JournalStorage
from optuna.storages.journal import JournalFileBackend, JournalFileOpenLock
from optuna.trial import TrialState

from heretic.checkpoint import (
    CheckpointAlreadyRunning,
    CheckpointRunLock,
    completed_trial_count,
    fail_interrupted_trials,
    inherit_recorded_revisions,
    restore_checkpoint_plugin_settings,
    resume_configuration_differences,
)


class CheckpointResumeTests(unittest.TestCase):
    def test_omitted_revisions_are_pinned_to_the_journal_values(self) -> None:
        requested = {
            "model_commit": None,
            "good_prompts": [
                {"dataset": "org/prompts", "commit": None, "split": "train"}
            ],
        }
        recorded = {
            "model_commit": "model-sha",
            "good_prompts": [
                {
                    "dataset": "org/prompts",
                    "commit": "dataset-sha",
                    "split": "train",
                }
            ],
        }

        self.assertEqual(
            inherit_recorded_revisions(requested, recorded),
            {
                "model_commit": "model-sha",
                "good_prompts": [
                    {
                        "dataset": "org/prompts",
                        "commit": "dataset-sha",
                        "split": "train",
                    }
                ],
            },
        )

    def test_resume_compares_configuration_and_ignores_output_choices(self) -> None:
        recorded = {
            "model": "org/model",
            "model_commit": "model-sha",
            "n_trials": 4,
            "good_prompts": [{"dataset": "org/prompts", "split": "train"}],
            "checkpoint_action": None,
            "trial_index": None,
            "model_action": None,
        }
        requested = {
            **recorded,
            "checkpoint_action": "continue",
            "trial_index": 0,
            "model_action": "save",
        }

        self.assertEqual(resume_configuration_differences(requested, recorded), [])

        changed = {**requested, "good_prompts": [{"dataset": "other/prompts"}]}
        self.assertEqual(
            resume_configuration_differences(changed, recorded), ["good_prompts"]
        )
        self.assertIn(
            "model_commit",
            resume_configuration_differences(
                {**requested, "model_commit": "different-sha"}, recorded
            ),
        )
        self.assertIn(
            "n_trials",
            resume_configuration_differences({**requested, "n_trials": 5}, recorded),
        )

    def test_plugin_defaults_added_to_the_journal_do_not_hide_explicit_changes(
        self,
    ) -> None:
        requested = {"scorer": {"KeywordRate": {"threshold": 0.4}}}
        recorded = {"scorer": {"KeywordRate": {"threshold": 0.4, "batch_size": 8}}}

        self.assertEqual(
            resume_configuration_differences(
                requested, recorded, allow_added_plugin_defaults=True
            ),
            [],
        )
        changed = {"scorer": {"KeywordRate": {"threshold": 0.5}}}
        self.assertEqual(
            resume_configuration_differences(
                changed, recorded, allow_added_plugin_defaults=True
            ),
            ["scorer.KeywordRate.threshold"],
        )
        self.assertIn(
            "scorer.KeywordRate.batch_size",
            resume_configuration_differences(requested, recorded),
        )
        self.assertEqual(resume_configuration_differences({}, recorded), ["scorer"])

    def test_resume_restores_effective_plugin_settings_after_config_match(self) -> None:
        requested = {"model": "org/model", "n_trials": 4}
        recorded = {
            "scorer": {"KeywordRate": {"good_prompts": [{"commit": "pinned"}]}},
            "modifier": {"ARA": {"rank": 8}},
        }

        self.assertEqual(
            restore_checkpoint_plugin_settings(requested, recorded),
            {**requested, **recorded},
        )

    def test_checkpoint_lock_rejects_a_second_process_owner(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "study.jsonl"
            first = CheckpointRunLock(checkpoint)
            second = CheckpointRunLock(checkpoint)
            first.acquire()
            try:
                with self.assertRaises(CheckpointAlreadyRunning):
                    second.acquire()
            finally:
                first.release()

            second.acquire()
            second.release()

    def test_resume_preserves_completed_trials_and_retries_running_trial(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "study.jsonl"
            file_lock = JournalFileOpenLock(str(checkpoint))
            storage = JournalStorage(
                JournalFileBackend(str(checkpoint), lock_obj=file_lock)
            )
            study = optuna.create_study(
                storage=storage,
                study_name="heretic",
                direction="minimize",
            )
            study.optimize(lambda trial: trial.suggest_float("x", 0.0, 1.0), n_trials=1)

            interrupted_trial = study.ask()
            interrupted_trial.suggest_float("x", 0.0, 1.0)

            resumed_storage = JournalStorage(
                JournalFileBackend(
                    str(checkpoint),
                    lock_obj=JournalFileOpenLock(str(checkpoint)),
                )
            )
            resumed_study = optuna.load_study(
                study_name="heretic", storage=resumed_storage
            )

            self.assertEqual(completed_trial_count(resumed_study), 1)
            self.assertEqual(fail_interrupted_trials(resumed_study), 1)
            self.assertEqual(
                resumed_study.trials[interrupted_trial.number].state,
                TrialState.FAIL,
            )
            resumed_study.optimize(
                lambda trial: trial.suggest_float("x", 0.0, 1.0), n_trials=2
            )

            self.assertEqual(completed_trial_count(resumed_study), 3)
            self.assertEqual(len(resumed_study.trials), 4)
            self.assertEqual(resumed_study.trials[0].state, TrialState.COMPLETE)


if __name__ == "__main__":
    unittest.main()
