"""Tests for subgroup robustness evaluation."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import pandas as pd

from src import run_pipeline, run_subgroups


class SubgroupRobustnessTests(unittest.TestCase):

    def _run_synthetic_experiment(self):
        X_val = pd.DataFrame({
            "BILL_AMT1": range(60),
            "SEX": [1] * 30 + [2] * 30,
            "AGE": [65] * 17 + [40] * 43,
        })
        y_val = pd.Series([index % 2 for index in range(60)])
        metrics = {
            "f1": 0.5,
            "recall": 0.4,
            "roc_auc": 0.7,
        }

        with TemporaryDirectory() as output_dir:
            with (
                patch.object(
                    run_subgroups,
                    "prepare_validation_data",
                    return_value=(
                        X_val,
                        y_val,
                        object(),
                        object(),
                        {},
                        11.0,
                    ),
                ),
                patch.object(run_subgroups, "SEVERITIES", (0.15,)),
                patch.object(run_subgroups, "SEEDS", (7,)),
                patch.object(run_subgroups, "OUTPUT_DIR", Path(output_dir)),
                patch.object(
                    run_subgroups,
                    "evaluate_model",
                    return_value=metrics,
                ),
                patch.object(
                    run_subgroups,
                    "inject_missingness",
                    wraps=run_pipeline.inject_missingness,
                ) as inject_spy,
                patch.object(
                    run_subgroups,
                    "recover_missingness",
                    wraps=run_subgroups.recover_missingness,
                ) as recovery_spy,
            ):
                results, summary, exclusions = (
                    run_subgroups.run_experiment()
                )

        return (
            X_val,
            results,
            summary,
            exclusions,
            inject_spy,
            recovery_spy,
        )

    def test_mask_matches_pipeline_inject_missingness(self):
        X_val, _, _, _, inject_spy, recovery_spy = (
            self._run_synthetic_experiment()
        )

        self.assertEqual(inject_spy.call_count, 1)
        call = inject_spy.call_args.kwargs
        expected = run_pipeline.inject_missingness(
            X_batch=X_val,
            rate=0.15,
            seed=7,
        )
        self.assertIs(call["X_batch"], X_val)
        self.assertEqual(call["rate"], 0.15)
        self.assertEqual(call["seed"], 7)
        actual_masked = recovery_spy.call_args_list[0].kwargs["X_batch"]
        self.assertTrue(
            expected["BILL_AMT1"].isna().equals(
                actual_masked["BILL_AMT1"].isna()
            )
        )

    def test_small_group_is_excluded_with_reason(self):
        _, _, _, exclusions, _, _ = self._run_synthetic_experiment()

        age_65_plus = exclusions.set_index("group").loc["AGE 65+"]
        self.assertEqual(age_65_plus["n_rows"], 17)
        self.assertEqual(age_65_plus["reason"], "fewer than 30 rows")

    def test_relative_loss_signs_mark_worse_as_positive(self):
        self.assertAlmostEqual(
            run_subgroups._relative_loss_pct(0.5, 0.4),
            20.0,
        )
        self.assertAlmostEqual(
            run_subgroups._relative_loss_pct(0.5, 0.6),
            -20.0,
        )

    def test_pass_requires_all_three_safety_checks(self):
        self.assertTrue(
            run_subgroups._passes_safety_checks(10.0, 10.0, 0.5)
        )
        self.assertFalse(
            run_subgroups._passes_safety_checks(10.01, 0.0, 0.0)
        )
        self.assertFalse(
            run_subgroups._passes_safety_checks(0.0, 10.01, 0.0)
        )
        self.assertFalse(
            run_subgroups._passes_safety_checks(0.0, 0.0, 0.51)
        )


if __name__ == "__main__":
    unittest.main()
