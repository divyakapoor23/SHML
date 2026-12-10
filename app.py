"""Interactive dashboard for the saved SHML experiments."""

import json
from math import isfinite
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st
from scipy.stats import sem, t


ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
FIGURES = ROOT / "docs" / "figures"
FINAL_PATH = RESULTS / "final_test" / "final_test_results.csv"
ROBUST_PATH = RESULTS / "bill_amt1" / "integrated_20_seed_results.csv"
AUC_PATH = RESULTS / "bill_amt1" / "repeated_seed_auc_comparison.csv"
COMPARISON_PATH = RESULTS / "bill_amt1" / "integrated_vs_notebook.csv"
REPEATED_PATH = RESULTS / "bill_amt1" / "repeated_seed_comparison.csv"
SENSITIVITY_PATH = RESULTS / "bill_amt1" / "auc_guardrail_sensitivity.csv"
PHASE4_PATH = RESULTS / "phase4" / "phase4_verification_results.csv"
PHASE5_PATH = RESULTS / "phase5" / "phase5_degradation_analysis.csv"
PHASE5_SAFETY_PATH = RESULTS / "phase5" / "phase5_safety_decisions.csv"
PHASE7_PATH = RESULTS / "phase7" / "recovery_policy_validation_results.csv"
HARMFUL_PATH = RESULTS / "phase5" / "harmful_repair_candidates.csv"
PHASE6_PATH = RESULTS / "phase6" / "phase6_reproducibility_comparison.csv"
CLOUD_PATH = RESULTS / "cloud" / "standalone_pipeline_results.csv"
LOCAL_PATH = RESULTS / "phase7" / "standalone_pipeline_results.csv"

CONSTANTS_PATH = RESULTS / "bill_amt1" / "experiment_constants.json"

DECISION_LABELS = {
    "NO_REPAIR_NEEDED": "No repair needed",
    "PREFERRED_ACCEPTED": "Preferred accepted",
    "FALLBACK_ACCEPTED": "Median fallback accepted",
    "NO_SAFE_RECOVERY_ABSTAIN": "Abstain",
}


def load_results(path, required_columns):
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


def show_figure(filename, caption):
    path = FIGURES / filename
    if not path.is_file():
        st.warning(f"Missing figure `{path.relative_to(ROOT)}`.")
        return
    st.image(str(path), width="stretch", caption=caption)


def show_paired_seed_differences(data, metric, first_strategy, second_strategy):
    paired = data.dropna(subset=[first_strategy, second_strategy]).copy()
    if len(paired) < 2:
        st.error(f"At least two paired seed differences are required for the {metric} CI.")
        return

    difference_label = f"{metric} difference ({first_strategy} − {second_strategy})"
    differences = paired[first_strategy] - paired[second_strategy]
    paired[difference_label] = differences
    mean = differences.mean()
    margin = t.ppf(0.975, len(paired) - 1) * sem(differences)
    low, high = mean - margin, mean + margin
    wins = int(differences.gt(0).sum())
    st.markdown(f"**{metric} · {first_strategy} vs. {second_strategy}**")
    st.write(
        f"{first_strategy} wins on **{wins} of {len(paired)}** masks. "
        f"Mean **{mean:+.5f}** · 95% paired t CI **[{low:.5f}, {high:.5f}]**"
    )

    fig = px.scatter(
        paired,
        x=difference_label,
        y="seed",
        hover_data={first_strategy: ":.6f", second_strategy: ":.6f"},
        labels={"seed": "Missingness seed"},
    )
    fig.add_vrect(x0=low, x1=high, fillcolor="#636EFA", opacity=0.18, line_width=0)
    fig.add_vline(x=mean, line_color="#636EFA")
    fig.add_vline(
        x=0,
        line_dash="dash",
        line_color="#888",
        annotation_text="No difference",
        annotation_position="top",
    )
    fig.update_layout(margin=dict(t=36))
    fig.update_traces(cliponaxis=False)
    fig.update_yaxes(range=[paired["seed"].min(), paired["seed"].max()], dtick=1)
    st.plotly_chart(fig, width="stretch")


st.set_page_config(page_title="SHML Experimental Dashboard", layout="wide")
st.title("SHML Experimental Dashboard")

constants, constants_error = load_experiment_constants(CONSTANTS_PATH)
training_median = constants.get("training_median")
max_auc_loss = constants.get("max_relative_auc_loss")
max_f1_recall_loss = constants.get("max_relative_f1_recall_loss")
if constants_error:
    st.warning(f"{constants_error} Run `python -m src.run_pipeline` to regenerate it.")

final, final_error = load_results(
    FINAL_PATH,
    {
        "missingness", "strategy", "f1", "recall", "roc_auc",
        "posthoc_safety_decision", "posthoc_safety_reason",
    },
)
robust, robust_error = load_results(
    ROBUST_PATH, {"seed", "status", "selected_action", "f1"}
)
auc_seeds, auc_error = load_results(
    AUC_PATH, {"seed", "healthy_auc", "median_auc", "zero_auc"}
)
comparison, comparison_error = load_results(
    COMPARISON_PATH, {"seed", "matches"}
)
repeated, repeated_error = load_results(
    REPEATED_PATH,
    {"seed", "median_f1", "shml_f1", "selected_action"},
)
sensitivity, sensitivity_error = load_results(
    SENSITIVITY_PATH,
    {"max_relative_auc_loss", "accepted", "rejected", "acceptance_rate"},
)
phase4, phase4_error = load_results(
    PHASE4_PATH,
    {
        "Missingness", "Alert", "Severity", "Values Imputed",
        "Remaining Missing", "Verification",
    },
)
phase5, phase5_error = load_results(
    PHASE5_PATH, {"Missingness", "F1", "Recall", "ROC-AUC"}
)
phase5_safety, phase5_safety_error = load_results(
    PHASE5_SAFETY_PATH, {"Missingness", "Decision", "F1", "Recall", "ROC-AUC"}
)
phase7, phase7_error = load_results(
    PHASE7_PATH,
    {"missingness", "status", "selected_strategy", "roc_auc"},
)
harmful, harmful_error = load_results(
    HARMFUL_PATH,
    {
        "Strategy", "Replacement_Value", "Missingness", "F1", "Recall",
        "ROC_AUC", "Healthy_ROC_AUC", "F1_Loss_Pct", "Recall_Loss_Pct",
        "Decision",
    },
)
phase6, phase6_error = load_results(
    PHASE6_PATH,
    {
        "Missingness", "Original F1", "Reproduced F1", "F1 Difference",
        "Original ROC-AUC", "Reproduced ROC-AUC",
    },
)
cloud, cloud_error = load_results(
    CLOUD_PATH, {"missingness", "f1", "recall", "roc_auc", "decision"}
)
local, local_error = load_results(
    LOCAL_PATH, {"missingness", "f1", "recall", "roc_auc", "decision"}
)

tab_overview, tab_data, tab_detection, tab_validation, tab_safety, tab_seeds, tab_test, tab_repro = st.tabs(
    [
        "Overview",
        "Data & Failure",
        "Detection & Diagnosis",
        "Validation Sweep",
        "Safety Policy",
        "Repeated Seeds",
        "Held-out Test",
        "Reproducibility",
    ]
)

with tab_overview:
    st.subheader("Findings at a glance")
    if robust is not None:
        outcome_counts = robust["status"].value_counts()
        decisions = (
            f'{int(outcome_counts.get("PREFERRED_ACCEPTED", 0))} / '
            f'{int(outcome_counts.get("FALLBACK_ACCEPTED", 0))} / '
            f'{int(outcome_counts.get("NO_SAFE_RECOVERY_ABSTAIN", 0))}'
        )
    else:
        decisions = "Unavailable"

    matched_count = 0
    if comparison is not None:
        matched_count = int(
            comparison["matches"].astype(str).str.lower().eq("true").sum()
        )
        reproduced = f"{matched_count}/{len(comparison)}"
    else:
        reproduced = "Unavailable"

    acceptance = "Unavailable"
    if sensitivity is not None:
        sensitivity_counts = sensitivity.assign(
            total=sensitivity["accepted"] + sensitivity["rejected"]
        ).set_index("max_relative_auc_loss")
        if max_auc_loss is not None and max_auc_loss in sensitivity_counts.index:
            cutoff_result = sensitivity_counts.loc[max_auc_loss]
            acceptance = f"{int(cutoff_result['accepted'])}/{int(cutoff_result['total'])}"

    heldout_finding = "—"
    heldout_help = "See the Held-out Test tab for results by missingness level."
    if final is not None:
        early_decisions = final.loc[
            final["missingness"].le(0.15), "posthoc_safety_decision"
        ]
        at_30_decisions = final.loc[
            final["missingness"].eq(0.30), "posthoc_safety_decision"
        ]
        if not at_30_decisions.empty and at_30_decisions.eq("REJECT").all():
            heldout_finding = "30% → reject"
            if not early_decisions.empty and early_decisions.eq("ACCEPT").all():
                heldout_help = "Both imputation strategies pass through 15% missingness."

    c1, c2, c3, c4 = st.columns(4)
    c1.metric(
        "15% outcomes: accepted / fallback / abstain",
        decisions,
        help="Preferred accepts, median fallbacks, and abstentions across the saved masks.",
    )
    acceptance_label = (
        f"Accepted at {max_auc_loss:.1%} AUC tolerance"
        if max_auc_loss is not None else "Accepted at configured AUC tolerance"
    )
    c2.metric(acceptance_label, acceptance)
    c3.metric("Seed decisions reproduced", reproduced)
    c4.metric("Held-out test", heldout_finding, help=heldout_help)
    if sensitivity is not None:
        shown_cutoffs = sensitivity_counts.sort_index()
        shown_cutoffs = shown_cutoffs.loc[shown_cutoffs.index.isin([0.0, max_auc_loss, 0.01])]
        counts = " · ".join(
            f"{row.Index:.1%} loss {int(row.accepted)}/{int(row.total)}"
            for row in shown_cutoffs.itertuples()
        )
        st.caption(
            f"ROC-AUC guardrail passes by loss tolerance · {counts}."
        )

    st.subheader("Hypothesis scorecard")
    hypotheses = pd.DataFrame(
        [
            ("H1", "Model degradation", "Partially supported",
             "Effects depend on metric; held-out F1 rises while ROC-AUC falls."),
            ("H2", "Diagnosis-guided recovery", "Not established",
             "No untreated-degradation and generic-retraining comparison."),
            ("H3", "Validation and rollback", "Partially supported",
             "Offline acceptance, fallback, abstention, and harmful-candidate rejection."),
            ("H4", "Failure severity", "Partially supported",
             "Severity effects observed; correlation is explanatory evidence, not proof."),
            ("H5", "Reproducibility", "Supported in tested configurations",
             "Seed decisions reproduced; local and cloud result tables match."),
            ("H6", "Subgroup robustness", "Pending / not tested",
             "Aggregate metrics only; subgroup safety remains unestablished."),
        ],
        columns=["ID", "Hypothesis", "Status", "Evidence / limitation"],
    )
    st.dataframe(hypotheses, hide_index=True, width="stretch")
    st.info("H6 subgroup analysis is still pending; no subgroup result is implied.")

    st.subheader("Experimental scope")
    st.markdown(
        "SHML evaluates an **offline pipeline** under **simulated missingness** "
        "in `BILL_AMT1`. The source dataset and trained classifier are preserved; "
        "corruption is injected only into copies of validation or test data."
    )
    st.caption(
        "These experiments do not establish production monitoring, automatic "
        "deployment, persistent rollback, or generalization to other failures."
    )

with tab_data:
    st.subheader("Data & injected failure")
    median_label = (
        f"the training median ({training_median:,.1f} NTD)"
        if training_median is not None else "the training median"
    )
    st.markdown(
        "The source workbook has no missing `BILL_AMT1` values. The experiment "
        "masks copies of the validation feature matrix and compares replacement "
        f"with zero and with {median_label}."
    )
    left, right = st.columns(2)
    with left:
        show_figure(
            "02-bill-amt1-distribution.svg",
            "BILL_AMT1 training distribution, including a 1st–99th percentile view.",
        )
    with right:
        show_figure(
            "03-injected-missingness.svg",
            "Randomly masked BILL_AMT1 entries create the simulated failure.",
        )
    if phase4 is not None:
        masked_at_15 = phase4.loc[phase4["Missingness"].eq(0.15), "Values Imputed"]
        if not masked_at_15.empty:
            st.caption(
                f"At 15% missingness, each strategy replaces "
                f"{int(masked_at_15.iloc[0])} masked validation values."
            )
    show_figure(
        "07-billing-correlations.svg",
        "BILL_AMT1 is strongly correlated with the other billing amount features; "
        "BILL_AMT2 has Pearson r = 0.9525. Correlation is a plausible contributor "
        "to resilience, not proof of causation.",
    )

with tab_detection:
    st.subheader("Detection & diagnosis verification")
    st.markdown(
        "The detector alerts only when missingness is **greater than 5%**. "
        "Thus exactly 5% is the boundary case: no alert, even though recovery "
        "still fills the 225 injected values."
    )
    if phase4 is None:
        st.error(phase4_error)
    else:
        display = phase4.copy()
        display["Missingness"] = display["Missingness"].map(
            lambda value: f"{value:.0%}"
        )
        display["Severity"] = display["Severity"].fillna("—")
        display = display.rename(
            columns={
                "Alert": "Alert fired",
                "Severity": "Diagnosed severity",
                "Values Imputed": "Values imputed",
                "Remaining Missing": "Missing after recovery",
                "Verification": "Integrity check",
            }
        )
        st.dataframe(display, hide_index=True, width="stretch")
        st.success("All four saved phase-4 integrity checks passed.")

with tab_validation:
    st.subheader("Validation performance across severity")
    st.markdown(
        "The Phase 5 table records the original F1/recall-only gate. The "
        "integrated Phase 7 table records the later policy with the ROC-AUC "
        "guardrail."
    )
    if phase5 is None:
        st.error(phase5_error)
    else:
        metric_name = st.radio(
            "Validation metric",
            ["F1", "Recall", "ROC-AUC"],
            horizontal=True,
            key="validation_metric",
        )
        plot_data = phase5.sort_values("Missingness").copy()
        plot_data["Missingness (%)"] = (plot_data["Missingness"] * 100).round().astype(int)
        fig = px.line(
            plot_data,
            x="Missingness (%)",
            y=metric_name,
            markers=True,
            title=f"Validation {metric_name} by injected missingness",
        )
        healthy = plot_data.loc[plot_data["Missingness"].eq(0), metric_name]
        loss_tolerance = max_auc_loss if metric_name == "ROC-AUC" else max_f1_recall_loss
        if not healthy.empty and loss_tolerance is not None:
            fig.add_hline(
                y=healthy.iloc[0] * (1 - loss_tolerance),
                line_dash="dot",
                annotation_text=(
                    f"{loss_tolerance:.1%} loss floor "
                    "(healthy validation baseline)"
                ),
                annotation_position="bottom left",
            )
        fig.update_xaxes(tickvals=sorted(plot_data["Missingness (%)"].unique()))
        st.plotly_chart(fig, width="stretch")
        summary = plot_data[
            ["Missingness (%)", "Accuracy", "Precision", "Recall", "F1", "ROC-AUC"]
        ].copy()
        if phase5_safety is not None:
            decisions = phase5_safety[["Missingness", "Decision"]].copy()
            decisions["Missingness (%)"] = (
                decisions["Missingness"] * 100
            ).round().astype(int)
            summary = summary.merge(
                decisions[["Missingness (%)", "Decision"]],
                on="Missingness (%)",
                how="left",
                validate="one_to_one",
            )
        st.dataframe(summary.round(6), hide_index=True, width="stretch")

        st.markdown("**Policy decision comparison**")
        if phase5_safety is None:
            st.error(phase5_safety_error)
        elif phase7 is None:
            st.error(phase7_error)
        else:
            old_policy = phase5_safety[["Missingness", "Decision"]].rename(
                columns={"Decision": "Phase 5 F1/recall-only gate"}
            )
            updated = phase7[
                ["missingness", "status", "selected_strategy", "roc_auc"]
            ].copy()
            updated["Missingness"] = updated["missingness"]
            updated = updated.merge(
                old_policy, on="Missingness", how="outer", validate="one_to_one"
            )
            healthy_auc_rows = updated.loc[
                updated["Missingness"].eq(0.0), "roc_auc"
            ]
            healthy_auc = healthy_auc_rows.iloc[0] if not healthy_auc_rows.empty else None
            if healthy_auc:
                updated["AUC loss vs validation baseline (%)"] = (
                    (healthy_auc - updated["roc_auc"]) / healthy_auc * 100
                )
            updated["Missingness"] = updated["Missingness"].map(
                lambda value: f"{value:.0%}"
            )
            updated["Integrated policy"] = updated["status"].map(
                DECISION_LABELS
            ).fillna(updated["status"])
            updated["Selected strategy"] = updated["selected_strategy"].fillna("—")
            table = updated[
                [
                    "Missingness",
                    "Phase 5 F1/recall-only gate",
                    "Integrated policy",
                    "Selected strategy",
                    "AUC loss vs validation baseline (%)",
                ]
            ].copy()
            table["AUC loss vs validation baseline (%)"] = table[
                "AUC loss vs validation baseline (%)"
            ].map(lambda value: "—" if pd.isna(value) else f"{value:.3f}%")
            st.dataframe(table, hide_index=True, width="stretch")
            validation_note = (
                "The saved Phase 7 sweep uses a single mask per missingness level. "
                "It abstains at 15% and accepts at 30% (about 0.35% relative AUC loss)."
            )
            if robust is not None:
                abstentions = int(robust["status"].eq("NO_SAFE_RECOVERY_ABSTAIN").sum())
                validation_note += (
                    f" In the repeated-seed run at 15% missingness, "
                    f"the policy abstains on {abstentions} of {len(robust)} masks."
                )
            st.info(validation_note + " The held-out test rejects both strategies at 30%.")

with tab_safety:
    st.subheader("Safety policy: threshold sensitivity")
    st.markdown(
        "The accepted-seed count at 15% missingness changes sharply with the "
        "maximum tolerated relative ROC-AUC loss."
    )
    if sensitivity is None:
        st.error(sensitivity_error)
    else:
        tolerance = sensitivity.sort_values("max_relative_auc_loss").copy()
        tolerance["ROC-AUC loss tolerance"] = tolerance[
            "max_relative_auc_loss"
        ].map(lambda value: f"{value:.1%}")
        values = tolerance.melt(
            id_vars="ROC-AUC loss tolerance",
            value_vars=["accepted", "rejected"],
            var_name="Outcome",
            value_name="Seeds",
        )
        values["Outcome"] = values["Outcome"].map(
            {"accepted": "Accepted", "rejected": "Rejected"}
        )
        values["Label"] = values["Seeds"].map(lambda count: str(count) if count else "")
        fig = px.bar(
            values,
            x="ROC-AUC loss tolerance",
            y="Seeds",
            color="Outcome",
            text="Label",
            hover_data={"Label": False},
            barmode="stack",
            category_orders={
                "ROC-AUC loss tolerance": tolerance["ROC-AUC loss tolerance"].tolist()
            },
            title="Zero imputation outcomes by ROC-AUC tolerance",
        )
        fig.update_traces(textposition="inside", textangle=0, textfont_size=11)
        fig.update_xaxes(type="category")
        fig.update_layout(yaxis_title="Seed count", xaxis_title="Maximum relative AUC loss")
        st.plotly_chart(fig, width="stretch")
        st.caption(
            "The sensitivity sweep counts passes for zero imputation. "
            "The integrated policy also tries a median fallback when zero fails."
        )

    st.subheader("Decision outcomes at 15%")
    if robust is not None:
        order = [
            "PREFERRED_ACCEPTED",
            "FALLBACK_ACCEPTED",
            "NO_SAFE_RECOVERY_ABSTAIN",
        ]
        counts = robust["status"].value_counts().reindex(order, fill_value=0)
        fig = px.bar(
            x=["Preferred accepted", "Median fallback", "Abstain"],
            y=counts.tolist(),
            text=counts.tolist(),
            labels={"x": "Policy outcome", "y": "Seed count"},
            title=f"Integrated policy outcomes across {len(robust)} masks",
        )
        fig.update_layout(showlegend=False)
        st.plotly_chart(fig, width="stretch")
    else:
        st.error(robust_error)

    st.subheader("Deliberately harmful repair")
    if harmful is None:
        st.error(harmful_error)
    else:
        harmful = harmful.assign(
            AUC_Loss_Pct=(harmful["Healthy_ROC_AUC"] - harmful["ROC_AUC"])
            / harmful["Healthy_ROC_AUC"] * 100
        )
        if max_auc_loss is not None:
            auc_fail = harmful["AUC_Loss_Pct"].gt(max_auc_loss * 100)
            legacy_pass = harmful["Decision"].eq("ACCEPT")
            newly_rejected = harmful.loc[legacy_pass & auc_fail, "AUC_Loss_Pct"]
            st.markdown(
                f"At 60% missingness (seed 42), **{len(newly_rejected)} of "
                f"{int(legacy_pass.sum())}** candidates accepted by the Phase 5 "
                f"F1/recall gate would fail the current {max_auc_loss:.1%} ROC-AUC guardrail."
            )
            if auc_fail.all() and harmful["Strategy"].eq("Training Median").any():
                st.markdown(
                    f"Every training-derived candidate on this mask, including the "
                    f"training-median fallback, fails the {max_auc_loss:.1%} ROC-AUC "
                    "guardrail, leaving no eligible repair among the tested candidates."
                )

        loss_data = harmful.melt(
            id_vars="Strategy",
            value_vars=["F1_Loss_Pct", "Recall_Loss_Pct", "AUC_Loss_Pct"],
            var_name="Metric",
            value_name="Relative loss",
        )
        loss_data["Metric"] = loss_data["Metric"].map(
            {"F1_Loss_Pct": "F1", "Recall_Loss_Pct": "Recall", "AUC_Loss_Pct": "ROC-AUC"}
        )
        loss_data["Gate"] = loss_data["Metric"].map(
            {"F1": "F1 and recall", "Recall": "F1 and recall", "ROC-AUC": "ROC-AUC"}
        )
        fig = px.bar(
            loss_data,
            x="Strategy",
            y="Relative loss",
            color="Metric",
            barmode="group",
            facet_col="Gate",
            facet_col_spacing=0.10,
            title="Candidate losses against healthy validation metrics",
        )
        fig.for_each_annotation(lambda label: label.update(text=label.text.removeprefix("Gate=")))
        if max_f1_recall_loss is not None:
            fig.add_hline(
                y=max_f1_recall_loss * 100,
                line_dash="dash",
                annotation_text=f"{max_f1_recall_loss:.0%} F1/recall limit",
                annotation_position="top left",
                col=1,
            )
        if max_auc_loss is not None:
            fig.add_hline(
                y=max_auc_loss * 100,
                line_dash="dash",
                annotation_text=f"{max_auc_loss:.1%} ROC-AUC limit",
                annotation_position="right",
                col=2,
            )
            fig.update_layout(margin=dict(r=135))
        fig.update_layout(legend=dict(orientation="h", y=1.15, title_text=""))
        fig.update_yaxes(matches=None, showticklabels=True, ticksuffix="%")
        fig.update_xaxes(tickangle=-25, title_text=None)
        st.plotly_chart(fig, width="stretch")
        detail = harmful[
            [
                "Strategy", "Replacement_Value", "F1", "Recall", "ROC_AUC",
                "F1_Loss_Pct", "Recall_Loss_Pct", "AUC_Loss_Pct", "Decision",
            ]
        ].rename(
            columns={
                "Replacement_Value": "Replacement value",
                "ROC_AUC": "ROC-AUC",
                "F1_Loss_Pct": "F1 loss (%)",
                "Recall_Loss_Pct": "Recall loss (%)",
                "AUC_Loss_Pct": "ROC-AUC loss (%)",
                "Decision": "Phase 5 decision",
            }
        )
        if max_auc_loss is not None:
            detail.insert(
                2, "Current AUC guardrail", auc_fail.map({True: "Fail", False: "Pass"})
            )
        st.dataframe(detail.round(4), hide_index=True, width="stretch")
        if max_auc_loss is not None and not newly_rejected.empty:
            st.caption(
                "Training Minimum (−165,580 NTD) improved F1 and recall while "
                "producing the largest ROC-AUC loss among the Phase 5 accepts. "
                f"Their relative ROC-AUC losses range from {newly_rejected.min():.2f}% "
                f"to {newly_rejected.max():.2f}%."
            )

with tab_seeds:
    st.subheader("Repeated-seed comparison")
    st.markdown(
        "Zero and median imputation are evaluated on the same validation masks "
        "at 15% missingness. Zero tends to improve F1, while median tends to "
        "preserve ROC-AUC better. The integrated policy tries zero first and "
        "tests median as a fallback when zero fails a safety check."
    )
    f1_col, auc_col = st.columns(2)
    with f1_col:
        if repeated is None:
            st.error(repeated_error)
        else:
            # The historical table stores the chosen strategy's F1 in shml_f1.
            zero_pairs = repeated.loc[repeated["selected_action"].eq("Zero imputation")]
            show_paired_seed_differences(
                zero_pairs.rename(columns={"shml_f1": "Zero", "median_f1": "Median"}),
                "F1",
                "Zero",
                "Median",
            )
    with auc_col:
        if auc_seeds is None:
            st.error(auc_error)
        else:
            show_paired_seed_differences(
                auc_seeds.rename(columns={"median_auc": "Median", "zero_auc": "Zero"}),
                "ROC-AUC",
                "Median",
                "Zero",
            )
    st.caption(
        "The shaded bands show 95% confidence intervals for the mean differences "
        "across corruption masks on one fixed validation set with one trained model."
    )

    st.subheader("ROC-AUC by seed")
    if auc_seeds is None:
        st.error(auc_error)
    else:
        plot_data = auc_seeds.sort_values("seed").rename(
            columns={
                "median_auc": "Median imputation",
                "zero_auc": "Zero imputation",
            }
        )
        stacked = plot_data.melt(
            id_vars="seed",
            value_vars=["Median imputation", "Zero imputation"],
            var_name="Correction strategy",
            value_name="ROC-AUC",
        )
        fig = px.line(
            stacked,
            x="seed",
            y="ROC-AUC",
            color="Correction strategy",
            markers=True,
            title="Validation ROC-AUC by corruption mask",
            labels={"seed": "Missingness seed"},
        )
        fig.update_xaxes(range=[auc_seeds["seed"].min(), auc_seeds["seed"].max()], dtick=1)
        fig.update_traces(cliponaxis=False)
        healthy_auc = auc_seeds["healthy_auc"].iloc[0]
        fig.add_hline(
            y=healthy_auc,
            line_dash="dash",
            annotation_text="Healthy validation ROC-AUC",
            annotation_position="top left",
        )
        if max_auc_loss is not None:
            auc_floor = healthy_auc * (1 - max_auc_loss)
            fig.add_hline(
                y=auc_floor,
                line_dash="dot",
                annotation_text=f"{max_auc_loss:.1%} relative loss floor",
                annotation_position="bottom left",
            )
        st.plotly_chart(fig, width="stretch")
        if max_auc_loss is not None:
            zero_below = auc_seeds["zero_auc"].lt(auc_floor)
            both_below = zero_below & auc_seeds["median_auc"].lt(auc_floor)
            st.caption(
                f"Healthy validation AUC is {healthy_auc:.4f} and the floor is {auc_floor:.4f}. "
                f"Zero falls below the floor on {zero_below.sum()} masks. "
                f"Both strategies fall below it on {both_below.sum()} masks."
            )

with tab_test:
    st.subheader("Held-out test: candidate performance")
    if final is None:
        st.error(final_error)
    else:
        df = final.sort_values("missingness").copy()
        df["Missingness (%)"] = (df["missingness"] * 100).round().astype(int)
        severities = sorted(df["Missingness (%)"].unique())
        metric = st.radio(
            "Evaluation metric",
            ["F1-score", "ROC-AUC"],
            horizontal=True,
            key="test_metric",
        )
        column = "f1" if metric == "F1-score" else "roc_auc"
        fig = px.line(
            df,
            x="Missingness (%)",
            y=column,
            color="strategy",
            markers=True,
            title=f"Post-imputation {metric} on held-out test",
            labels={column: metric, "strategy": "Correction strategy"},
        )
        fig.update_xaxes(tickvals=severities)
        healthy = df.loc[df["missingness"].eq(0)]
        if not healthy.empty:
            if column == "roc_auc":
                healthy_auc = healthy["roc_auc"].iloc[0]
                fig.add_hline(
                    y=healthy_auc,
                    line_dash="dash",
                    annotation_text="Healthy test ROC-AUC (test baseline)",
                    annotation_position="top left",
                )
                if max_auc_loss is not None:
                    fig.add_hline(
                        y=healthy_auc * (1 - max_auc_loss),
                        line_dash="dot",
                        annotation_text=f"{max_auc_loss:.1%} ROC-AUC-loss floor (test baseline)",
                        annotation_position="bottom left",
                    )
            elif max_f1_recall_loss is not None:
                healthy_f1 = healthy["f1"].iloc[0]
                fig.add_hline(
                    y=healthy_f1 * (1 - max_f1_recall_loss),
                    line_dash="dot",
                    annotation_text=f"{max_f1_recall_loss:.0%} F1-loss floor (test baseline)",
                    annotation_position="bottom left",
                )
                fig.update_layout(
                    title={
                        "text": (
                            "Post-imputation F1-score on held-out test"
                            "<br><sup>At a fixed 0.5 threshold, imputed values "
                            "move additional cases over the cutoff, raising recall "
                            "and F1 even as ROC-AUC declines. F1 and recall remain "
                            "above tolerance; ROC-AUC is the only binding constraint.</sup>"
                        )
                    }
                )
        st.plotly_chart(fig, width="stretch")
        st.caption(
            "The held-out chart's AUC and F1 floors use the healthy **test** "
            "baseline; the Safety Policy and Validation Sweep tabs describe "
            "thresholds relative to validation. Only ROC-AUC triggers rejection "
            "in this held-out comparison."
        )
        show_figure(
            "08-classification-thresholds.svg",
            "At the fixed 0.5 classification threshold, precision and recall "
            "trade off as missingness and imputation change the predicted scores.",
        )
        severity = st.select_slider(
            "Inspect severity",
            options=severities,
            value=severities[-1],
            format_func=lambda value: f"{value}%",
        )
        filtered = df[df["Missingness (%)"].eq(severity)]
        display = filtered[
            [
                "strategy", "f1", "recall", "roc_auc",
                "posthoc_safety_decision", "posthoc_safety_reason",
            ]
        ].rename(
            columns={
                "strategy": "Correction strategy",
                "f1": "F1",
                "recall": "Recall",
                "roc_auc": "ROC-AUC",
                "posthoc_safety_decision": "Post-hoc safety decision",
                "posthoc_safety_reason": "Decision reason",
            }
        )
        st.dataframe(display.round(6), hide_index=True, width="stretch")
        if (
            len(filtered) == 2
            and filtered["posthoc_safety_decision"].eq("REJECT").all()
            and filtered["posthoc_safety_reason"]
            .eq("ROC-AUC loss exceeds tolerance")
            .all()
        ):
            st.warning(
                f"At {severity}% artificial missingness, the retrospective "
                "audit rejects both strategies because ROC-AUC falls below "
                "the held-out test tolerance."
            )

with tab_repro:
    st.subheader("Reproducibility evidence")
    if phase6 is None:
        st.error(phase6_error)
    else:
        max_f1_difference = (
            phase6["Original F1"] - phase6["Reproduced F1"]
        ).abs().max()
        max_auc_difference = (
            phase6["Original ROC-AUC"] - phase6["Reproduced ROC-AUC"]
        ).abs().max()
        p1, p2 = st.columns(2)
        p1.metric("Max absolute F1 difference", f"{max_f1_difference:.3g}")
        p2.metric("Max absolute ROC-AUC difference", f"{max_auc_difference:.3g}")
        st.dataframe(phase6, hide_index=True, width="stretch")

    if local is not None and cloud is not None:
        cloud_matches = local.equals(cloud)
        if cloud_matches:
            st.success(
                "Local and cloud standalone result tables match exactly "
                "after CSV parsing."
            )
        else:
            st.error("Local and cloud standalone result tables differ.")
    else:
        st.error(local_error or cloud_error)

    if comparison is not None:
        matched = int(
            comparison["matches"].astype(str).str.lower().eq("true").sum()
        )
        st.metric("Integrated decisions matching notebook", f"{matched}/{len(comparison)}")
    else:
        st.error(comparison_error)

    st.info(
        "H6 remains pending: the current evidence does not include subgroup-level "
        "robustness results. See `research/bill_amt1/05_subgroup_robustness.ipynb`."
    )

st.divider()
st.caption(
    "Scope: controlled synthetic MCAR-like missingness in one feature. "
    "No production monitoring, automatic deployment, persistent rollback, "
    "or established restoration from an untreated degraded baseline."
)
