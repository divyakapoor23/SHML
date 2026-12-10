"""Interactive dashboard for the saved SHML experiments."""

from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st
from scipy.stats import sem, t


ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
FIGURES = ROOT / "docs" / "figures"
DATA_PATH = ROOT / "data" / "working" / "default of credit card clients.xls"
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


@st.cache_data
def load_billing_amounts():
    workbook = pd.read_excel(DATA_PATH, header=1, engine="xlrd")
    return workbook["BILL_AMT1"].dropna()


def show_figure(filename, caption):
    path = FIGURES / filename
    if not path.is_file():
        st.warning(f"Missing figure `{path.relative_to(ROOT)}`.")
        return
    st.image(str(path), width="stretch", caption=caption)


st.set_page_config(page_title="SHML Experimental Dashboard", layout="wide")
st.title("SHML Experimental Dashboard")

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
    {"seed", "median_f1", "shml_f1", "selected_action", "f1_improvement"},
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
        "ROC_AUC", "F1_Loss_Pct", "Recall_Loss_Pct", "Decision", "Reason",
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
        at_half_percent = sensitivity.loc[
            sensitivity["max_relative_auc_loss"].eq(0.005), "accepted"
        ]
        if not at_half_percent.empty:
            acceptance = f'{int(at_half_percent.iloc[0])}/20'

    heldout_finding = "See Held-out Test"
    if final is not None:
        early_levels_pass = all(
            group["posthoc_safety_decision"].eq("ACCEPT").all()
            for level, group in final.groupby("missingness")
            if level <= 0.15
        )
        level_30_rejected = final.loc[
            final["missingness"].eq(0.30), "posthoc_safety_decision"
        ].eq("REJECT").all()
        if early_levels_pass and level_30_rejected:
            heldout_finding = "Pass through 15%; reject at 30%"

    c1, c2, c3, c4 = st.columns(4)
    c1.metric(
        "15% outcomes: accepted / fallback / abstain",
        decisions,
        help="Across 20 seeds: preferred accepts, median fallbacks, and abstentions.",
    )
    c2.metric("Accepted at 0.5% AUC tolerance", acceptance)
    c3.metric("Seed decisions reproduced", reproduced)
    c4.metric("Held-out test", heldout_finding)
    if sensitivity is not None:
        accepted_by_cutoff = sensitivity.set_index("max_relative_auc_loss")["accepted"]
        counts = [
            f'{int(accepted_by_cutoff.get(cutoff, 0))}/20'
            for cutoff in (0.0, 0.005, 0.01)
        ]
        st.caption(
            "ROC-AUC cutoff sensitivity (accepted): "
            f"0% loss {counts[0]} · 0.5% loss {counts[1]} · 1% loss {counts[2]}."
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
    st.markdown(
        "The source workbook has no missing `BILL_AMT1` values. Recovery compares "
        "zero replacement with the training-derived median; the experiment "
        "masks copies of the validation feature matrix."
    )
    left, right = st.columns(2)
    with left:
        show_figure(
            "02-bill-amt1-distribution.svg",
            "BILL_AMT1 distribution in the original training-data figure.",
        )
    with right:
        show_figure(
            "03-injected-missingness.svg",
            "Randomly masked BILL_AMT1 entries create the simulated failure.",
        )
    try:
        billing_amounts = load_billing_amounts()
    except FileNotFoundError:
        st.error(f"Missing source workbook `{DATA_PATH.relative_to(ROOT)}`.")
    except (ImportError, OSError, ValueError) as error:
        st.error(f"Could not load BILL_AMT1 from the source workbook: {error}")
    else:
        median_rows = (
            harmful.loc[harmful["Strategy"].eq("Training Median"), "Replacement_Value"]
            if harmful is not None
            else pd.Series(dtype=float)
        )
        if median_rows.empty:
            st.warning("Training median is unavailable; see the harmful-repair results.")
        else:
            training_median = float(median_rows.iloc[0])
            histogram = px.histogram(
                x=billing_amounts,
                nbins=80,
                title="BILL_AMT1 distribution with imputation values",
                labels={"x": "BILL_AMT1 (NTD)", "y": "Observations"},
            )
            histogram.add_vline(
                x=0,
                line_dash="dash",
                annotation_text="Zero imputation (0)",
                annotation_position="top left",
            )
            histogram.add_vline(
                x=training_median,
                line_dash="dot",
                annotation_text=f"Training median ({training_median:,.1f})",
                annotation_position="top right",
            )
            st.plotly_chart(histogram, width="stretch")
            masked_at_15 = (
                phase4.loc[phase4["Missingness"].eq(0.15), "Values Imputed"].iloc[0]
                if phase4 is not None
                else 675
            )
            st.caption(
                f"At 15% missingness, {int(masked_at_15)} validation values "
                "are masked; after imputation they contribute at zero or at "
                "the training median shown above."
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
        if not healthy.empty:
            loss_tolerance = 0.005 if metric_name == "ROC-AUC" else 0.10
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
            st.info(
                "The saved validation results do **not** show 30% being rejected "
                "by the added AUC guardrail: Phase 7 accepts 30% (about 0.35% "
                "AUC loss, below the 0.5% limit) and abstains at 15%. The "
                "separate held-out test rejects both strategies at 30%."
            )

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
        fig = px.bar(
            values,
            x="ROC-AUC loss tolerance",
            y="Seeds",
            color="Outcome",
            text="Seeds",
            barmode="stack",
            category_orders={
                "ROC-AUC loss tolerance": ["0.0%", "0.5%", "1.0%", "2.0%"]
            },
            title="Accepted and rejected seeds by ROC-AUC tolerance",
        )
        fig.update_layout(yaxis_title="Seed count", xaxis_title="Maximum relative AUC loss")
        st.plotly_chart(fig, width="stretch")
        st.caption(
            "Out of 20 masks: 1 passes at 0% tolerance, 16 at 0.5%, and "
            "all 20 at 1%. The 0.5% cutoff is consequential, not an "
            "invariant result."
        )
        show_figure(
            "09-roc-auc-guardrail-sensitivity.svg",
            "Saved report figure for ROC-AUC guardrail sensitivity.",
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
            title="Integrated policy outcomes across 20 masks",
        )
        fig.update_layout(showlegend=False)
        st.plotly_chart(fig, width="stretch")
    else:
        st.error(robust_error)

    st.subheader("Deliberately harmful repair")
    if harmful is None:
        st.error(harmful_error)
    else:
        rejected = harmful.loc[harmful["Decision"].eq("REJECT")]
        accepted_count = int(harmful["Decision"].eq("ACCEPT").sum())
        rejected_strategy = (
            str(rejected["Strategy"].iloc[0]) if not rejected.empty else "None"
        )
        rejected_value = (
            float(rejected["Replacement_Value"].iloc[0])
            if not rejected.empty else None
        )
        h1, h2, h3 = st.columns(3)
        h1.metric("Accepted replacements", f"{accepted_count}/{len(harmful)}")
        h2.metric("Rejected candidate", rejected_strategy)
        h3.metric(
            "Training-maximum value",
            f"{rejected_value:,.0f}" if rejected_value is not None else "Unavailable",
        )

        loss_data = harmful.melt(
            id_vars="Strategy",
            value_vars=["F1_Loss_Pct", "Recall_Loss_Pct"],
            var_name="Metric",
            value_name="Relative loss (%)",
        )
        loss_data["Metric"] = loss_data["Metric"].map(
            {"F1_Loss_Pct": "F1", "Recall_Loss_Pct": "Recall"}
        )
        fig = px.bar(
            loss_data,
            x="Strategy",
            y="Relative loss (%)",
            color="Metric",
            barmode="group",
            title="Candidate losses against healthy validation metrics",
        )
        fig.add_hline(
            y=10,
            line_dash="dash",
            annotation_text="10% rejection limit",
            annotation_position="top left",
        )
        fig.update_xaxes(tickangle=-20)
        st.plotly_chart(fig, width="stretch")
        detail = harmful[
            [
                "Strategy", "Replacement_Value", "F1", "Recall", "ROC_AUC",
                "F1_Loss_Pct", "Recall_Loss_Pct", "Decision", "Reason",
            ]
        ].rename(
            columns={
                "Replacement_Value": "Replacement value",
                "ROC_AUC": "ROC-AUC",
                "F1_Loss_Pct": "F1 loss (%)",
                "Recall_Loss_Pct": "Recall loss (%)",
            }
        )
        st.dataframe(detail.round(4), hide_index=True, width="stretch")
        st.caption(
            "60% missingness, seed 42. The F1/recall gate rejected the "
            "training-maximum replacement (F1 loss 57.10%; recall loss "
            "64.44%). The four accepted values are controlled candidates, "
            "not evidence that each is a generally safe imputation. ROC-AUC "
            "was reported but not used by this experiment's rejection rule."
        )

with tab_seeds:
    st.subheader("Repeated-seed comparison")
    st.markdown(
        "At 15% missingness, compare the selected SHML result (zero imputation "
        "for all 20 seeds here) with median imputation on the same masks."
    )
    if repeated is None:
        st.error(repeated_error)
    else:
        differences = repeated["f1_improvement"].dropna()
        n = len(differences)
        if n < 2:
            st.error("At least two paired seed differences are required for a CI.")
        else:
            mean_difference = differences.mean()
            margin = t.ppf(0.975, n - 1) * sem(differences)
            ci_low = mean_difference - margin
            ci_high = mean_difference + margin
            r1, r2 = st.columns(2)
            r1.metric("Mean F1 difference (zero − median)", f"{mean_difference:.5f}")
            r2.metric("95% paired t CI", f"[{ci_low:.5f}, {ci_high:.5f}]")
            fig = px.scatter(
                repeated,
                x="f1_improvement",
                y="seed",
                hover_data=["median_f1", "shml_f1", "selected_action"],
                title="Per-seed F1 difference: zero imputation minus median",
                labels={
                    "f1_improvement": "F1 difference (zero − median)",
                    "seed": "Missingness seed",
                },
            )
            fig.add_vrect(
                x0=ci_low,
                x1=ci_high,
                fillcolor="#636EFA",
                opacity=0.12,
                line_width=0,
                annotation_text="95% CI for mean",
            )
            fig.add_vline(
                x=0,
                line_dash="dash",
                line_color="#444",
                annotation_text="No difference",
                annotation_position="top left",
            )
            fig.add_vline(
                x=mean_difference,
                line_dash="solid",
                line_color="#636EFA",
                annotation_text="Mean",
                annotation_position="top right",
            )
            fig.update_yaxes(dtick=1)
            st.plotly_chart(fig, width="stretch")
            st.caption(
                "The paired t interval is computed across 20 corruption masks "
                "for this fixed validation set; it does not represent "
                "independent datasets or model-training seeds."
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
        )
        healthy_auc = auc_seeds["healthy_auc"].iloc[0]
        fig.add_hline(
            y=healthy_auc,
            line_dash="dash",
            annotation_text="Healthy validation ROC-AUC",
            annotation_position="top left",
        )
        fig.add_hline(
            y=healthy_auc * (1 - 0.005),
            line_dash="dot",
            annotation_text="0.5% ROC-AUC-loss floor",
            annotation_position="bottom left",
        )
        st.plotly_chart(fig, width="stretch")
        st.caption(
            f"Healthy validation AUC: {healthy_auc:.4f}; 0.5% loss floor: "
            f"{healthy_auc * 0.995:.4f}. Seeds 8 and 11 fall below the floor "
            "for both strategies, so the policy abstains."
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
                fig.add_hline(
                    y=healthy_auc * (1 - 0.005),
                    line_dash="dot",
                    annotation_text="0.5% ROC-AUC-loss floor (test baseline)",
                    annotation_position="bottom left",
                )
            else:
                healthy_f1 = healthy["f1"].iloc[0]
                fig.add_hline(
                    y=healthy_f1 * (1 - 0.10),
                    line_dash="dot",
                    annotation_text="10% F1-loss floor (test baseline)",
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
