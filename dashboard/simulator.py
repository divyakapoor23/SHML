"""Explore a single validation mask with user-selected safety tolerances."""

import pandas as pd
import streamlit as st

from dashboard.components import metric_format, status_badge, style_decisions
from dashboard.results import file_version
from src.detection import detect_feature_missingness
from src.diagnosis import diagnose_failure
from src.run_pipeline import DATA_PATH, FEATURE, MAX_AUC_LOSS, assess_candidate, inject_missingness
from src.run_robustness import prepare_validation_data
from src.safety import MAX_F1_RECALL_LOSS, evaluate_recovery_safety


DEMO_SCENARIOS = {
    "Healthy data": (0, 1, "No repair needed"),
    "Successful recovery": (15, 1, "Zero accepted"),
    "Fallback recovery": (15, 0, "Median accepted"),
    "Unsafe recovery": (15, 8, "Abstain"),
}
INPUT_KEYS = ("sim_severity", "sim_seed", "sim_f1_limit", "sim_recall_limit", "sim_auc_limit")
METRIC_LABELS = {"F1": "f1", "Recall": "recall", "ROC-AUC": "roc_auc"}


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
            "strategy": candidate["action"],
            "passed": gate["decision"] == "ACCEPT",
            "checks": gate["checks"],
            "reason": gate["reason"] if candidate["integrity"] else candidate["reason"],
            "metrics": scores,
            "losses": {
                "F1": gate["f1_loss_pct"],
                "Recall": gate["recall_loss_pct"],
                "ROC-AUC": gate["auc_loss_pct"],
            },
        })

    selected = next((row for row in rows if row["passed"]), None)
    if selected is not None:
        selected["selected"] = True
        outcome = "PREFERRED_ACCEPTED" if selected is rows[0] else "FALLBACK_ACCEPTED"
    else:
        outcome = "NO_SAFE_RECOVERY_ABSTAIN" if rows else "NO_REPAIR_NEEDED"
    return outcome, rows


def set_simulation(settings):
    st.session_state["simulation"] = settings
    st.session_state.update(dict(zip(INPUT_KEYS, settings, strict=True)))


def run_demo(limits):
    severity, seed, _ = DEMO_SCENARIOS[st.session_state["sim_demo"]]
    set_simulation((severity, seed, *limits))


def reset_simulation(defaults):
    st.session_state["sim_demo"] = None
    set_simulation(defaults)


def show_safety_results(rows, healthy):
    checks = pd.DataFrame({"Safety check": ["Data integrity", *METRIC_LABELS, "Final decision"]})
    for row in rows:
        status = {True: "Pass", False: "Fail", None: "Not evaluated"}
        decision = "Rejected"
        if row["passed"]:
            decision = "Selected" if row.get("selected") else "Passed · not selected"
        label = row["strategy"].removesuffix(" imputation")
        checks[label] = [status[row["checks"][check]] for check in checks["Safety check"][:-1]] + [decision]

    st.subheader("Recovery safety checks")
    st.dataframe(
        style_decisions(checks, checks.columns[1:], fallback_columns=("Median",)),
        hide_index=True, width="stretch",
    )
    selected = next((row for row in rows if row.get("selected")), None)
    if selected:
        announce = st.info if selected["strategy"] == "Median imputation" else st.success
        announce(f"Selected recovery · {selected['strategy']}")
    for row in rows:
        if not row["passed"]:
            st.write(f"**{row['strategy']} rejected.** {row['reason']}.")

    st.subheader("Candidate performance")
    reference = {"Strategy": "Healthy baseline", "Decision": "Reference"}
    for label, key in METRIC_LABELS.items():
        reference[label] = healthy[key]
        reference[f"{label} loss"] = 0.0
    performance = [reference]
    for row in rows:
        record = {
            "Strategy": row["strategy"],
            "Decision": "Selected" if row.get("selected") else
            "Passed · not selected" if row["passed"] else "Rejected",
        }
        if row.get("selected") and row["strategy"] == "Median imputation":
            record["Decision"] = "Median fallback accepted"
        for label, key in METRIC_LABELS.items():
            record[label] = row["metrics"].get(key)
            record[f"{label} loss"] = row["losses"][label]
        performance.append(record)
    st.dataframe(
        style_decisions(pd.DataFrame(performance), ["Decision"]), hide_index=True, width="stretch",
        column_config=metric_format(METRIC_LABELS) | {
            f"{metric} loss": st.column_config.NumberColumn(format="%.3f%%")
            for metric in METRIC_LABELS
        },
    )
    st.caption("Losses are relative to the healthy validation baseline. Negative values indicate improvement.")


def show_simulator(constants):
    st.header("Experiment simulator")
    st.write(
        "Mask one validation batch and try a recovery policy with your own safety tolerances. "
        "These exploratory runs leave the saved research results intact."
    )
    research_limits = (MAX_F1_RECALL_LOSS * 100, MAX_F1_RECALL_LOSS * 100, MAX_AUC_LOSS * 100)
    defaults = (15, 42,
                constants.get("max_relative_f1_recall_loss", MAX_F1_RECALL_LOSS) * 100,
                constants.get("max_relative_f1_recall_loss", MAX_F1_RECALL_LOSS) * 100,
                constants.get("max_relative_auc_loss", MAX_AUC_LOSS) * 100)
    st.subheader("Demonstration scenarios")
    demo_name = st.selectbox(
        "Demonstration scenario", tuple(DEMO_SCENARIOS), index=None, key="sim_demo",
        help="Each preset uses a fixed mask and the original research safety limits.",
    )
    if demo_name is not None:
        demo_severity, demo_seed, expected = DEMO_SCENARIOS[demo_name]
        st.caption(f"{demo_severity}% missingness · seed {demo_seed} · expected outcome **{expected}**.")
    with st.container(horizontal=True):
        st.button(
            "Run preset", type="primary", disabled=demo_name is None,
            on_click=run_demo, args=(research_limits,),
        )
        st.button("Reset to defaults", on_click=reset_simulation, args=(defaults,))

    current = st.session_state.get("simulation", defaults)
    for key, value in zip(INPUT_KEYS, current, strict=True):
        st.session_state.setdefault(key, value)
    with st.form("simulate_mask"):
        left, right = st.columns(2)
        severity = left.slider(
            "Missingness severity", 0, 60, format="%d%%", key="sim_severity",
            help="Percentage of validation rows whose BILL_AMT1 value is masked.",
        )
        seed = right.number_input(
            "Corruption seed", 0, 2**32 - 1, step=1, key="sim_seed",
            help="Selects which rows are masked. The same seed and severity reproduce the same mask.",
        )
        f1, recall, auc = st.columns(3)
        f1_limit = f1.number_input(
            "Max F1 loss (%)", 0.0, 100.0, step=0.5, key="sim_f1_limit",
            help="Largest permitted relative drop in F1, which combines precision and recall.",
        )
        recall_limit = recall.number_input(
            "Max recall loss (%)", 0.0, 100.0, step=0.5, key="sim_recall_limit",
            help="Largest permitted relative drop in the share of actual defaults detected.",
        )
        auc_limit = auc.number_input(
            "Max ROC-AUC loss (%)", 0.0, 100.0, step=0.05, key="sim_auc_limit",
            help="Largest permitted relative drop in ranking quality. Enter 0.5 for a 0.5% loss limit.",
        )
        if st.form_submit_button("Run simulation"):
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
    outcome_label = {
        "NO_REPAIR_NEEDED": "No repair needed",
        "PREFERRED_ACCEPTED": "Zero imputation accepted",
        "FALLBACK_ACCEPTED": "Median fallback accepted",
        "NO_SAFE_RECOVERY_ABSTAIN": "Abstain",
    }[outcome]
    st.markdown(
        f"{status_badge(outcome_label)} "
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
    show_safety_results(rows, healthy)
    if outcome == "NO_SAFE_RECOVERY_ABSTAIN":
        st.info(
            "Abstention is a protective decision, not a system malfunction. When neither "
            "recovery strategy satisfies the predefined safety criteria, SHML rejects the "
            "proposed corrections rather than accepting an unsafe recovered state."
        )
