"""Evaluate BILL_AMT1 recovery safety across validation subgroups."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if not __package__:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.recovery import recover_missingness
from src.run_pipeline import FEATURE, MAX_AUC_LOSS, inject_missingness
from src.run_robustness import prepare_validation_data
from src.safety import MAX_F1_RECALL_LOSS
from src.evaluation import evaluate_model


OUTPUT_DIR = PROJECT_ROOT / "results" / "research" / "bill_amt1"
SEVERITIES = (0.15, 0.30)
SEEDS = range(20)
STRATEGIES = {
    "zero": "Zero imputation",
    "median": "Median imputation",
}


def _validation_groups(X_val):
    """Return the requested subgroup masks on validation rows."""
    age = X_val["AGE"]
    sex = X_val["SEX"]
    return {
        "SEX == 1": sex.eq(1),
        "SEX == 2": sex.eq(2),
        "AGE < 35": age.lt(35),
        "AGE 35-49": age.between(35, 49),
        "AGE 50-64": age.between(50, 64),
        "AGE 65+": age.ge(65),
    }


def _relative_loss_pct(healthy_value, repaired_value):
    """Compute relative performance loss; positive values mean worse."""
    if healthy_value == 0:
        return np.nan
    return (healthy_value - repaired_value) / healthy_value * 100


def _passes_safety_checks(f1_loss_pct, recall_loss_pct, auc_loss_pct):
    losses = (f1_loss_pct, recall_loss_pct, auc_loss_pct)
    if not all(np.isfinite(loss) for loss in losses):
        return False
    return (
        f1_loss_pct <= MAX_F1_RECALL_LOSS * 100
        and recall_loss_pct <= MAX_F1_RECALL_LOSS * 100
        and auc_loss_pct <= MAX_AUC_LOSS * 100
    )


def run_experiment():
    """Run the two-strategy, two-severity, 20-seed subgroup experiment."""
    X_val, y_val, model, scaler, _, training_median = (
        prepare_validation_data()
    )

    eligible_groups = {}
    exclusions = []
    for group, mask in _validation_groups(X_val).items():
        X_group = X_val.loc[mask]
        y_group = y_val.loc[mask]
        n_rows = len(X_group)
        n_defaults = int(y_group.sum())

        reasons = []
        if n_rows < 30:
            reasons.append("fewer than 30 rows")
        if y_group.nunique() < 2:
            reasons.append("only one class")
        if reasons:
            exclusions.append({
                "group": group,
                "n_rows": n_rows,
                "n_defaults": n_defaults,
                "reason": "; ".join(reasons),
            })
            continue

        healthy_metrics = evaluate_model(
            X_batch=X_group,
            y_true=y_group,
            model=model,
            scaler=scaler,
        )
        eligible_groups[group] = {
            "mask": mask,
            "n_rows": n_rows,
            "n_defaults": n_defaults,
            "healthy_metrics": healthy_metrics,
        }

    seed_records = []
    for severity in SEVERITIES:
        for seed in SEEDS:
            X_corrupted = inject_missingness(
                X_batch=X_val,
                rate=severity,
                seed=seed,
            )
            for strategy, action in STRATEGIES.items():
                X_repaired, _ = recover_missingness(
                    X_batch=X_corrupted,
                    diagnosis={
                        "feature": FEATURE,
                        "recovery_action": action,
                        "severity": severity,
                    },
                    training_median=training_median,
                )
                for group, details in eligible_groups.items():
                    mask = details["mask"]
                    repaired_metrics = evaluate_model(
                        X_batch=X_repaired.loc[mask],
                        y_true=y_val.loc[mask],
                        model=model,
                        scaler=scaler,
                    )
                    healthy_metrics = details["healthy_metrics"]
                    f1_loss_pct = _relative_loss_pct(
                        healthy_metrics["f1"], repaired_metrics["f1"]
                    )
                    recall_loss_pct = _relative_loss_pct(
                        healthy_metrics["recall"],
                        repaired_metrics["recall"],
                    )
                    auc_loss_pct = _relative_loss_pct(
                        healthy_metrics["roc_auc"],
                        repaired_metrics["roc_auc"],
                    )
                    seed_records.append({
                        "severity": severity,
                        "seed": seed,
                        "group": group,
                        "strategy": strategy,
                        "n_rows": details["n_rows"],
                        "n_defaults": details["n_defaults"],
                        "healthy_f1": healthy_metrics["f1"],
                        "healthy_recall": healthy_metrics["recall"],
                        "healthy_roc_auc": healthy_metrics["roc_auc"],
                        "f1": repaired_metrics["f1"],
                        "recall": repaired_metrics["recall"],
                        "roc_auc": repaired_metrics["roc_auc"],
                        "f1_loss_pct": f1_loss_pct,
                        "recall_loss_pct": recall_loss_pct,
                        "roc_auc_loss_pct": auc_loss_pct,
                        "passed_all_checks": _passes_safety_checks(
                            f1_loss_pct, recall_loss_pct, auc_loss_pct
                        ),
                    })

    seed_results = pd.DataFrame(seed_records)
    summary_records = []
    for (severity, group, strategy), rows in seed_results.groupby(
        ["severity", "group", "strategy"], sort=False
    ):
        first = rows.iloc[0]
        summary_records.append({
            "severity": severity,
            "group": group,
            "strategy": strategy,
            "n_rows": first["n_rows"],
            "n_defaults": first["n_defaults"],
            "healthy_f1": first["healthy_f1"],
            "healthy_recall": first["healthy_recall"],
            "healthy_roc_auc": first["healthy_roc_auc"],
            "mean_f1_loss_pct": rows["f1_loss_pct"].mean(),
            "mean_recall_loss_pct": rows["recall_loss_pct"].mean(),
            "mean_roc_auc_loss_pct": rows["roc_auc_loss_pct"].mean(),
            "masks_passing_all_checks": int(
                rows["passed_all_checks"].sum()
            ),
        })
    summary = pd.DataFrame(summary_records)
    exclusions_frame = pd.DataFrame(
        exclusions,
        columns=["group", "n_rows", "n_defaults", "reason"],
    )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    seed_results.to_csv(OUTPUT_DIR / "subgroup_seed_results.csv", index=False)
    summary.to_csv(OUTPUT_DIR / "subgroup_summary.csv", index=False)
    exclusions_frame.to_csv(
        OUTPUT_DIR / "subgroup_exclusions.csv", index=False
    )

    print("Subgroup robustness results saved to:", OUTPUT_DIR)
    print("Eligible groups:", ", ".join(eligible_groups) or "none")
    if exclusions:
        print("Excluded groups:")
        print(exclusions_frame.to_string(index=False))
    print("Seed-level rows:", len(seed_results))
    print("Summary rows:", len(summary))
    print("Test partition remains untouched.")
    return seed_results, summary, exclusions_frame


if __name__ == "__main__":
    run_experiment()
