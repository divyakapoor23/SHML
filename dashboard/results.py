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
