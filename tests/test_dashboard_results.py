"""Tests for dashboard summaries derived from saved experiment results."""

import unittest

import pandas as pd

from dashboard.results import summarize_subgroup_evidence


class SubgroupEvidenceSummaryTests(unittest.TestCase):

    def test_headline_counts_and_failure_checks_are_derived_from_rows(self):
        integrated = pd.DataFrame({
            "seed": [0, 1],
            "missingness": [0.15, 0.15],
            "status": ["PREFERRED_ACCEPTED", "PREFERRED_ACCEPTED"],
        })
        subgroup_rows = []
        for strategy in ("zero", "median"):
            for seed in (0, 1):
                for group in ("SEX == 1", "SEX == 2"):
                    failed_auc = (
                        strategy == "zero" and seed == 0 and group == "SEX == 1"
                    )
                    subgroup_rows.append({
                        "severity": 0.15,
                        "seed": seed,
                        "group": group,
                        "strategy": strategy,
                        "passed_all_checks": not failed_auc,
                        "f1_loss_pct": 0.0,
                        "recall_loss_pct": 0.0,
                        "roc_auc_loss_pct": 0.6 if failed_auc else 0.0,
                    })
        subgroup_results = pd.DataFrame(subgroup_rows)
        subgroup_summary = pd.DataFrame({
            "severity": [0.15] * 4,
            "group": ["SEX == 1", "SEX == 2"] * 2,
            "strategy": ["zero"] * 2 + ["median"] * 2,
        })

        evidence = summarize_subgroup_evidence(
            subgroup_results,
            integrated,
            subgroup_summary,
            max_f1_recall_loss=0.10,
            max_auc_loss=0.005,
        )

        self.assertEqual(evidence["affected_accepted_zero_masks"], 1)
        self.assertEqual(evidence["accepted_zero_masks"], 2)
        self.assertEqual(evidence["total_masks"], 2)
        self.assertEqual(
            evidence["masks_passing_all_groups"],
            {"zero": 1, "median": 2},
        )
        self.assertEqual(
            evidence["failure_counts"],
            {"F1": 0, "Recall": 0, "ROC-AUC": 1},
        )


if __name__ == "__main__":
    unittest.main()
