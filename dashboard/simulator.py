"""Explore a single validation mask with user-selected safety tolerances."""

import pandas as pd
import streamlit as st

from dashboard.components import DECISION_LABELS, metric_format, status_badge, style_decisions
from dashboard.results import file_version
from src.detection import detect_feature_missingness
from src.diagnosis import diagnose_failure
from src.run_pipeline import DATA_PATH, FEATURE, MAX_AUC_LOSS, assess_candidate, inject_missingness
from src.run_robustness import prepare_validation_data
from src.safety import MAX_F1_RECALL_LOSS, evaluate_recovery_safety


@st.cache_resource(show_spinner=False, max_entries=2)
def validation_setup(workbook_version):
    return prepare_validation_data()


@st.cache_data(show_spinner=False, max_entries=128)
def score_mask(severity, seed, workbook_version):
    features, labels, model, scaler, healthy, median = validation_setup(workbook_version)
    corrupted = inject_missingness(features, severity, seed)
    detection = detect_feature_missingness(corrupted, FEATURE)
    diagnosis = diagnose_failure(detection)
    missing_count = int(corrupted[FEATURE].isna().sum())
    candidates = []
    if missing_count:
        # Score both candidates on the same mask so their metrics are comparable.
        for action in ("Zero imputation", "Median imputation"):
            candidates.append(
                assess_candidate(corrupted, labels, diagnosis, action, median, healthy, model, scaler)
            )
    return detection, diagnosis, missing_count, len(features), healthy, candidates


def apply_safety_limits(candidates, healthy, f1_limit, recall_limit, auc_limit):
    rows = []
    for candidate in candidates:
        scores = candidate["metrics"] or {}
        gate = evaluate_recovery_safety(
            scores, healthy, candidate["integrity"],
            max_f1_loss=f1_limit, max_recall_loss=recall_limit, max_auc_loss=auc_limit,
        )
        rows.append({
            "Strategy": candidate["action"],
            "Safety gate": "Accept" if gate["decision"] == "ACCEPT" else "Reject",
            "F1": scores.get("f1"),
            "Recall": scores.get("recall"),
            "ROC-AUC": scores.get("roc_auc"),
            "Relative AUC loss": gate["auc_loss_pct"],
            "Reason": gate["reason"] if candidate["integrity"] else candidate["reason"],
        })

    outcome = "NO_SAFE_RECOVERY_ABSTAIN"
    if not rows:
        outcome = "NO_REPAIR_NEEDED"
    elif rows[0]["Safety gate"] == "Accept":
        outcome = "PREFERRED_ACCEPTED"
    elif rows[1]["Safety gate"] == "Accept":
        outcome = "FALLBACK_ACCEPTED"
    return outcome, rows


def show_simulator(constants):
    st.header("Experiment simulator")
    st.write(
        "Mask one validation batch and try a recovery policy with your own safety tolerances. "
        "These exploratory runs leave the saved research results intact."
    )
    current = st.session_state.get(
        "simulation",
        (15, 42, constants.get("max_relative_f1_recall_loss", MAX_F1_RECALL_LOSS) * 100,
         constants.get("max_relative_f1_recall_loss", MAX_F1_RECALL_LOSS) * 100,
         constants.get("max_relative_auc_loss", MAX_AUC_LOSS) * 100),
    )
    with st.form("simulate_mask"):
        left, right = st.columns(2)
        severity = left.slider(
            "Missingness severity", 0, 60, current[0], format="%d%%", key="sim_severity"
        )
        seed = right.number_input(
            "Corruption seed", 0, 2**32 - 1, current[1], step=1, key="sim_seed"
        )
        f1, recall, auc = st.columns(3)
        f1_limit = f1.number_input(
            "Max F1 loss (%)", 0.0, 100.0, float(current[2]), step=0.5, key="sim_f1_limit"
        )
        recall_limit = recall.number_input(
            "Max recall loss (%)", 0.0, 100.0, float(current[3]), step=0.5, key="sim_recall_limit"
        )
        auc_limit = auc.number_input(
            "Max ROC-AUC loss (%)", 0.0, 100.0, float(current[4]), step=0.05, key="sim_auc_limit"
        )
        if st.form_submit_button("Run simulation", type="primary"):
            current = (severity, seed, f1_limit, recall_limit, auc_limit)
            st.session_state["simulation"] = current

    severity, seed, f1_limit, recall_limit, auc_limit = current
    try:
        with st.spinner("Scoring validation candidates…"):
            detection, diagnosis, missing_count, size, healthy, candidates = score_mask(
                severity / 100, seed, file_version(DATA_PATH)
            )
    except (OSError, ValueError, ImportError):
        st.error("The simulator could not load the training workbook. Check the dataset and dashboard dependencies.")
        return
    outcome, rows = apply_safety_limits(
        candidates, healthy, f1_limit / 100, recall_limit / 100, auc_limit / 100
    )
    st.subheader("Simulation result")
    st.markdown(
        f"{status_badge(DECISION_LABELS[outcome])} "
        f"{status_badge('Alert fired' if detection['failure_detected'] else 'No alert')}"
    )
    a, b, c = st.columns(3)
    a.metric("Masked validation rows", f"{missing_count:,} / {size:,}", border=True)
    b.metric("Diagnosed severity", diagnosis["severity"], border=True)
    c.metric("Corruption seed", str(seed), border=True)
    st.caption(
        f"{diagnosis['failure_type']} · observed missingness {detection['current_missingness']:.2%} "
        f"· detector alerts above {detection['threshold']:.0%}."
    )

    if not rows:
        st.write("The validation batch is complete. No repair is needed.")
        return
    st.caption(
        f"Relative loss limits · F1 {f1_limit:g}% · recall {recall_limit:g}% · ROC-AUC {auc_limit:g}%."
    )
    table = pd.DataFrame([
        {"Strategy": "Healthy baseline", "Safety gate": "Reference", "F1": healthy["f1"],
         "Recall": healthy["recall"], "ROC-AUC": healthy["roc_auc"], "Relative AUC loss": 0.0,
         "Reason": "Healthy validation data"},
        *rows,
    ])
    st.dataframe(
        style_decisions(table, ["Safety gate"]), hide_index=True, width="stretch",
        column_config=metric_format(["F1", "Recall", "ROC-AUC"]) | {
            "Relative AUC loss": st.column_config.NumberColumn(format="%.3f%%"),
        },
    )
    st.caption("The policy selects the first passing candidate in order from zero to median.")
