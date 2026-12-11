
"""Recovery safety checks extracted from Phase 5."""

import numpy as np

MAX_F1_RECALL_LOSS = 0.10


def evaluate_recovery_safety(
    recovered_metrics,
    healthy_metrics,
    data_integrity_passed,
    max_f1_loss=MAX_F1_RECALL_LOSS,
    max_recall_loss=MAX_F1_RECALL_LOSS,
    max_auc_loss=None
):
    """
    Evaluate offline recovery acceptance criteria.

    max_auc_loss=None preserves the original safety policy.
    """

    required_metrics = [
        "accuracy", "precision", "recall", "f1", "roc_auc"
    ]

    metrics_valid = all(
        metric in recovered_metrics
        and np.isfinite(recovered_metrics[metric])
        and 0 <= recovered_metrics[metric] <= 1
        for metric in required_metrics
    )

    baseline_valid = all(
        metric in healthy_metrics
        and np.isfinite(healthy_metrics[metric])
        and 0 < healthy_metrics[metric] <= 1
        for metric in ["f1", "recall"]
    )

    # Validate optional tolerance
    if max_auc_loss is not None:
        if (
            not np.isfinite(max_auc_loss)
            or not 0 <= max_auc_loss <= 1
        ):
            raise ValueError(
                "max_auc_loss must be between 0 and 1"
            )

    if not metrics_valid or not baseline_valid:
        return {
            "decision": "REJECT",
            "reason": "Invalid evaluation metrics or baseline",
            "f1_loss_pct": np.nan,
            "recall_loss_pct": np.nan,
            "auc_loss_pct": np.nan,
            "checks": {
                "Data integrity": bool(data_integrity_passed),
                "F1": None,
                "Recall": None,
                "ROC-AUC": None,
            },
        }

    f1_loss = (
        healthy_metrics["f1"] - recovered_metrics["f1"]
    ) / healthy_metrics["f1"]

    recall_loss = (
        healthy_metrics["recall"] - recovered_metrics["recall"]
    ) / healthy_metrics["recall"]

    reasons = []

    checks = {
        "Data integrity": bool(data_integrity_passed),
        "F1": not bool(f1_loss > max_f1_loss),
        "Recall": not bool(recall_loss > max_recall_loss),
        "ROC-AUC": None,
    }
    if not checks["Data integrity"]:
        reasons.append("Data integrity check failed")

    if not checks["F1"]:
        reasons.append("F1 loss exceeds tolerance")

    if not checks["Recall"]:
        reasons.append("Recall loss exceeds tolerance")

    # Optional relative ROC-AUC loss guardrail
    auc_loss = np.nan

    if max_auc_loss is not None:
        baseline_auc = healthy_metrics.get(
            "roc_auc", np.nan
        )
        recovered_auc = recovered_metrics["roc_auc"]

        if (
            not np.isfinite(baseline_auc)
            or baseline_auc <= 0
            or baseline_auc > 1
        ):
            checks["ROC-AUC"] = False
            reasons.append(
                "Invalid ROC-AUC baseline"
            )
        else:
            auc_loss = (
                baseline_auc - recovered_auc
            ) / baseline_auc

            checks["ROC-AUC"] = bool(auc_loss <= max_auc_loss)
            if not checks["ROC-AUC"]:
                reasons.append(
                    "ROC-AUC loss exceeds tolerance"
                )

    # Calculate final decision AFTER all safety checks
    decision = "REJECT" if reasons else "ACCEPT"

    return {
        "decision": decision,
        "reason": "; ".join(reasons) if reasons else "All checks passed",
        "f1_loss_pct": f1_loss * 100,
        "recall_loss_pct": recall_loss * 100,
        "auc_loss_pct": auc_loss * 100,
        "checks": checks,
    }
