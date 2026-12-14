"""Load saved research outputs with cache invalidation for regenerated files."""

import json
from math import isfinite
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"


def file_version(path):
    try:
        info = path.stat()
    except OSError:
        return None
    return info.st_mtime_ns, info.st_size


def load_results(path, required_columns):
    return _load_versioned(path, file_version(path), required_columns)


@st.cache_data(max_entries=48, show_spinner=False)
def _load_versioned(path, version, required_columns):
    try:
        results = pd.read_csv(path)
    except FileNotFoundError:
        return None, f"Missing `{path.relative_to(ROOT)}`."
    except (OSError, UnicodeError, pd.errors.EmptyDataError, pd.errors.ParserError):
        return None, f"Could not read `{path.relative_to(ROOT)}` as a results CSV."

    missing_columns = sorted(required_columns.difference(results.columns))
    if missing_columns:
        return None, (
            f"`{path.relative_to(ROOT)}` is missing columns: "
            f"{', '.join(missing_columns)}."
        )
    if results.empty:
        return None, f"`{path.relative_to(ROOT)}` contains no results."
    return results, None


def load_experiment_constants(path):
    return _load_constants_version(path, file_version(path))


@st.cache_data(max_entries=8, show_spinner=False)
def _load_constants_version(path, version):
    name = path.relative_to(ROOT)
    try:
        constants = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}, f"Missing `{name}`."
    except (OSError, UnicodeError, ValueError):
        return {}, f"Could not read `{name}` as a JSON file."

    threshold_keys = ("max_relative_auc_loss", "max_relative_f1_recall_loss")
    if not isinstance(constants, dict):
        return {}, f"`{name}` must contain a JSON object."
    for key in ("training_median", *threshold_keys):
        value = constants.get(key)
        try:
            valid = type(value) in (int, float) and isfinite(value)
        except OverflowError:
            valid = False
        if not valid or (key in threshold_keys and not 0 <= value <= 1):
            return {}, f"`{name}` has a missing or invalid value for `{key}`."
    return constants, None


def load_paired_candidates(f1_results, auc_results, integrated_results):
    """Validate complete candidate pairs before calculating repeated-mask effects."""
    expected = set(integrated_results["seed"])
    if len(expected) < 2 or len(expected) != len(integrated_results):
        return None, "The integrated results need one unique row per mask."
    for label, results, columns in (
        ("F1", f1_results, ["median_f1", "shml_f1"]),
        ("ROC-AUC", auc_results, ["median_auc", "zero_auc"]),
    ):
        if set(results["seed"]) != expected or len(results) != len(expected):
            return None, f"The {label} candidate results do not cover each integrated mask exactly once."
        if results[columns].isna().any().any():
            return None, f"The {label} results are missing candidate scores."
    # shml_f1 is the chosen strategy in the historical export, which used zero for all masks.
    if not f1_results["selected_action"].eq("Zero imputation").all():
        return None, "The historical F1 export does not contain a zero score for every mask."
    return f1_results[["seed", "median_f1", "shml_f1"]].rename(
        columns={"median_f1": "Median F1", "shml_f1": "Zero F1"}
    ).merge(
        auc_results[["seed", "median_auc", "zero_auc"]].rename(
            columns={"median_auc": "Median ROC-AUC", "zero_auc": "Zero ROC-AUC"}
        ),
        on="seed", validate="one_to_one",
    ).sort_values("seed"), None


def summarize_subgroup_evidence(
    subgroup_results,
    integrated_results,
    subgroup_summary,
    max_f1_recall_loss,
    max_auc_loss,
):
    """Derive H6 headline counts and failed checks from saved validation rows."""
    severity = 0.15
    overall = integrated_results.loc[
        integrated_results["missingness"].eq(severity)
    ]
    accepted_zero_seeds = set(
        overall.loc[
            overall["status"].eq("PREFERRED_ACCEPTED"), "seed"
        ]
    )
    at_severity = subgroup_results.loc[
        subgroup_results["severity"].eq(severity)
    ]
    zero_rows = at_severity.loc[at_severity["strategy"].eq("zero")]
    accepted_zero_rows = zero_rows.loc[
        zero_rows["seed"].isin(accepted_zero_seeds)
    ]
    accepted_zero_passed = (
        accepted_zero_rows["passed_all_checks"]
        .astype(str)
        .str.lower()
        .eq("true")
    )
    failing_accepted_zero = accepted_zero_rows.loc[~accepted_zero_passed]

    expected_groups = int(
        subgroup_summary.loc[
            subgroup_summary["severity"].eq(severity), "group"
        ].nunique()
    )
    masks_passing_all_groups = {}
    for strategy in ("zero", "median"):
        strategy_rows = at_severity.loc[
            at_severity["strategy"].eq(strategy)
        ].copy()
        strategy_rows["_passed"] = (
            strategy_rows["passed_all_checks"]
            .astype(str)
            .str.lower()
            .eq("true")
        )
        per_seed = strategy_rows.groupby("seed").agg(
            group_count=("group", "nunique"),
            all_groups_pass=("_passed", "all"),
        )
        complete = per_seed["group_count"].eq(expected_groups)
        masks_passing_all_groups[strategy] = int(
            (complete & per_seed["all_groups_pass"]).sum()
        )

    failure_counts = {}
    for label, column, limit in (
        ("F1", "f1_loss_pct", max_f1_recall_loss),
        ("Recall", "recall_loss_pct", max_f1_recall_loss),
        ("ROC-AUC", "roc_auc_loss_pct", max_auc_loss),
    ):
        losses = pd.to_numeric(
            failing_accepted_zero[column], errors="coerce"
        )
        failure_counts[label] = int(
            (losses.isna() | losses.gt(limit * 100)).sum()
        )

    return {
        "affected_accepted_zero_masks": int(
            failing_accepted_zero["seed"].nunique()
        ),
        "accepted_zero_masks": len(accepted_zero_seeds),
        "total_masks": int(overall["seed"].nunique()),
        "masks_passing_all_groups": masks_passing_all_groups,
        "failure_counts": failure_counts,
    }
