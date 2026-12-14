"""Interactive dashboard for the saved SHML experiments."""

from importlib.metadata import PackageNotFoundError, version
from platform import python_version

import pandas as pd
import plotly.express as px
import streamlit as st


from dashboard.components import (
    DECISION_LABELS, GITHUB, METRIC_HELP, OUTCOME_COLORS, RESEARCH_PAPER, STRATEGY_COLORS,
    comparison_charts, metric_format, outcome_card, paired_summary, plot,
    show_figure, show_paired_seed_differences,
    show_workflow, status_badge, style_decisions,
)
from dashboard.results import (
    ROOT, RESULTS, load_experiment_constants, load_paired_candidates, load_results,
    summarize_subgroup_evidence,
)
FINAL_PATH = RESULTS / "final_test" / "final_test_results.csv"
ROBUST_PATH = RESULTS / "bill_amt1" / "integrated_20_seed_results.csv"
SUBGROUP_SEED_PATH = RESULTS / "research" / "bill_amt1" / "subgroup_seed_results.csv"
SUBGROUP_SUMMARY_PATH = RESULTS / "research" / "bill_amt1" / "subgroup_summary.csv"
SUBGROUP_EXCLUSIONS_PATH = RESULTS / "research" / "bill_amt1" / "subgroup_exclusions.csv"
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

EXPLORATORY_PATH = RESULTS / "research" / "bill_amt1" / "strategy_comparison_means.csv"

CONSTANTS_PATH = RESULTS / "bill_amt1" / "experiment_constants.json"
DATASET_SPLIT = {"Training": 21_000, "Validation": 4_500, "Testing": 4_500}

st.set_page_config(page_title="SHML Experimental Dashboard", layout="wide")
st.html(ROOT / "dashboard" / "styles.css")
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
    ROBUST_PATH, {"seed", "missingness", "status", "selected_action", "f1"}
)
subgroup_seed_results, subgroup_seed_error = load_results(
    SUBGROUP_SEED_PATH,
    {
        "severity", "seed", "group", "strategy", "passed_all_checks",
        "f1_loss_pct", "recall_loss_pct", "roc_auc_loss_pct",
    },
)
subgroup_summary, subgroup_summary_error = load_results(
    SUBGROUP_SUMMARY_PATH,
    {
        "severity", "group", "strategy", "n_rows", "n_defaults",
        "healthy_roc_auc", "mean_f1_loss_pct", "mean_recall_loss_pct",
        "mean_roc_auc_loss_pct", "masks_passing_all_checks",
    },
)
subgroup_exclusions, subgroup_exclusions_error = load_results(
    SUBGROUP_EXCLUSIONS_PATH, {"group", "n_rows", "n_defaults", "reason"}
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

def counts_label(count, data):
    return f"{count}/{len(data)}" if data is not None else "—"


def runtime_version(package):
    try:
        return version(package)
    except PackageNotFoundError:
        return "Unavailable"


paired_error = repeated_error or auc_error or robust_error
paired = None
if paired_error is None:
    paired, paired_error = load_paired_candidates(repeated, auc_seeds, robust)

subgroup_evidence = None
if (
    subgroup_seed_results is not None
    and subgroup_summary is not None
    and robust is not None
    and max_f1_recall_loss is not None
    and max_auc_loss is not None
):
    subgroup_evidence = summarize_subgroup_evidence(
        subgroup_seed_results,
        robust,
        subgroup_summary,
        max_f1_recall_loss,
        max_auc_loss,
    )

if subgroup_evidence is None:
    h6_evidence_text = (
        "Subgroup outcome counts are unavailable because required results "
        "or safety thresholds could not be loaded."
    )
else:
    failing_checks = [
        f"{name} ({count} subgroup-mask failures)"
        for name, count in subgroup_evidence["failure_counts"].items()
        if count
    ]
    failure_text = (
        ", ".join(failing_checks)
        if failing_checks else "no subgroup check failures"
    )
    all_group_passes = subgroup_evidence["masks_passing_all_groups"]
    h6_evidence_text = (
        f"At 15% missingness, "
        f"{subgroup_evidence['affected_accepted_zero_masks']} of "
        f"{subgroup_evidence['accepted_zero_masks']} overall zero-accepted masks "
        "had at least one subgroup fail. "
        f"{all_group_passes['zero']}/{subgroup_evidence['total_masks']} zero and "
        f"{all_group_passes['median']}/{subgroup_evidence['total_masks']} median "
        "masks passed every tested subgroup. "
        f"Failures were caused by {failure_text}."
    )

(tabs_overview, tab_simulator, tab_data, tab_detection, tab_validation,
 tab_safety, tab_seeds, tab_test, tab_repro) = st.tabs(
    ["Overview", "Simulator", "Data & Failure", "Detection & Diagnosis",
     "Validation Sweep", "Safety Policy", "Repeated Seeds", "Held-out Test", "Reproducibility"],
    key="dashboard_section",
    on_change="rerun",
)

with tabs_overview:
    if tabs_overview.open:
        st.write(
            "Self-healing machine learning (SHML) diagnoses missing billing data and tests "
            "whether imputation is safe for an offline credit-default classifier. This study "
            "uses simulated missingness in `BILL_AMT1`."
        )
        st.markdown("**30,000 observations | 23 predictors | Logistic Regression | BILL_AMT1**")
        with st.container(horizontal=True):
            st.link_button("GitHub repository", GITHUB)
            st.link_button("Background paper · NeurIPS 2024", RESEARCH_PAPER)

        st.subheader("Recovery outcomes at 15% missingness")
        outcomes = robust["status"].value_counts() if robust is not None else pd.Series(dtype=int)
        preferred = int(outcomes.get("PREFERRED_ACCEPTED", 0))
        fallback = int(outcomes.get("FALLBACK_ACCEPTED", 0))
        abstain = int(outcomes.get("NO_SAFE_RECOVERY_ABSTAIN", 0))
        c1, c2, c3, c4 = st.columns(4)
        outcome_card(c1, "outcome-preferred", "Zero imputation accepted", counts_label(preferred, robust))
        outcome_card(c2, "outcome-fallback", "Median fallback accepted", counts_label(fallback, robust))
        outcome_card(c3, "outcome-abstention", "No safe recovery", counts_label(abstain, robust))
        accepted = preferred + fallback
        acceptance_label = (
            f"Acceptance rate · {len(robust)} validation runs"
            if robust is not None else "Acceptance rate"
        )
        acceptance_help = (
            f"Accepted {accepted} of {len(robust)} repeated validation experiments at 15% "
            "missingness under the tested policy thresholds. This is not a general recovery "
            "rate across all possible machine-learning failures."
            if robust is not None else
            "Share of repeated validation experiments accepted under the tested policy "
            "thresholds; this is not a general recovery rate across all possible "
            "machine-learning failures."
        )
        outcome_card(
            c4, "outcome-acceptance", acceptance_label,
            f"{accepted / len(robust):.0%}" if robust is not None else "—",
            help=acceptance_help,
        )

        if phase5 is not None:
            healthy_rows = phase5.loc[phase5["Missingness"].eq(0)]
            if not healthy_rows.empty:
                st.subheader("Healthy validation baseline")
                for name, col in zip(("F1", "Recall", "ROC-AUC"), st.columns(3), strict=True):
                    col.metric(name, f"{healthy_rows.iloc[0][name]:.4f}", help=METRIC_HELP[name], border=True)

        if paired is not None:
            f1_wins, masks, f1_gain, _, _ = paired_summary(paired["Zero F1"] - paired["Median F1"])
            auc_wins, _, auc_gain, _, _ = paired_summary(paired["Median ROC-AUC"] - paired["Zero ROC-AUC"])
            with st.container(border=True):
                finding = "Zero leads on F1, median leads on ROC-AUC"
                if f1_wins <= masks / 2 or auc_wins <= masks / 2:
                    finding = "Paired F1 and ROC-AUC results"
                st.subheader(finding)
                st.write(
                    f"Across the same {masks} validation masks, zero wins on F1 "
                    f"**{f1_wins}/{masks}** times (mean difference {f1_gain:+.5f}). "
                    f"Median wins on ROC-AUC **{auc_wins}/{masks}** times "
                    f"(mean difference {auc_gain:+.5f})."
                )
                if finding == "Zero leads on F1, median leads on ROC-AUC":
                    st.write(
                        "F1 measures decisions at the chosen classification cutoff. "
                        "ROC-AUC measures how well the model ranks borrowers across cutoffs. "
                        "An imputation can improve those decisions while making the ranking "
                        "worse, so the policy checks both before serving a repair."
                    )
        show_workflow()
        with st.expander("Detailed SHML Decision Flowchart"):
            st.image(
                str(ROOT / "docs" / "figures" / "fowchart.svg"),
                caption="Decision flow for complete and corrupted validation batches.",
                width=500,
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
                ("H6", "Subgroup robustness", "Partially supported",
                 h6_evidence_text),
            ],
            columns=["ID", "Hypothesis", "Status", "Evidence / limitation"],
        )
        st.dataframe(hypotheses, hide_index=True, width="stretch")
        st.info(f"H6 is Partially supported. {h6_evidence_text}")

with tab_simulator:
    if tab_simulator.open:
        from dashboard.simulator import show_simulator

        show_simulator(constants)

with tab_data:
    if tab_data.open:
        st.subheader("Data & injected failure")
        st.write(
            "**BILL_AMT1** is the amount on a client's September 2005 credit card "
            "statement, in New Taiwan dollars. The study selected this single numerical "
            "predictor to isolate the effect of missing billing information on credit-default "
            "prediction. Related monthly bills also provide a basis for testing reconstruction."
        )
        total = sum(DATASET_SPLIT.values())
        st.subheader(f"Dataset split · {total:,} observations")
        split = pd.DataFrame({
            "Partition": list(DATASET_SPLIT),
            "Share": [count / total for count in DATASET_SPLIT.values()],
            "Observations": list(DATASET_SPLIT.values()),
            "Dataset": "Observations",
        })
        fig = px.bar(
            split, x="Share", y="Dataset", color="Partition",
            text="Share", hover_data={"Observations": ":,", "Dataset": False}, orientation="h",
            barmode="stack", color_discrete_sequence=["#166aaf", "#00796f", "#7a4db4"],
        )
        fig.update_traces(texttemplate="%{x:.0%}", textposition="inside", textfont_color="white")
        fig.update_xaxes(visible=False, range=[0, 1])
        fig.update_yaxes(visible=False)
        fig.update_layout(
            height=100, margin=dict(t=32, b=8, l=8, r=8), legend=dict(title_text=""),
        )
        plot(fig)
        for (partition, count), col in zip(DATASET_SPLIT.items(), st.columns(3), strict=True):
            col.metric(partition, f"{count:,}", border=True)
        median_label = (
            f"the training median ({training_median:,.1f} NTD)"
            if training_median is not None else "the training median"
        )
        st.markdown(
            "The source workbook has no missing `BILL_AMT1` values. The experiment "
            "randomly masks copies of the data to create a known failure, then compares replacement "
            f"with zero and with {median_label}."
        )
        st.caption(
            "Real data can be missing for systematic reasons, such as a broken source feed "
            "or records that are unavailable for a particular group. This experiment tests random masking."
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
            "Pearson's r measures how closely two values move together in a straight-line pattern. "
            "Near +1, they tend to rise together. Near 0, there is little linear relationship. "
            "Near −1, one tends to fall as the other rises. An r of 0.9525 for BILL_AMT1 "
            "and BILL_AMT2 shows that adjacent bills tend to move together.",
        )
        st.caption(
            "Strong correlation suggests that related billing features may contribute to model resilience. "
            "Establishing causation would require further evidence."
        )

with tab_detection:
    if tab_detection.open:
        st.subheader("Phase 4 detection and diagnosis")
        threshold = 0.05
        st.write(
            "**Detection** measures the increase in missingness and decides whether to raise an alert. "
            "**Diagnosis** identifies the affected feature, failure type, and severity."
        )
        st.write(
            f"The detector uses a strict **greater-than {threshold:.0%}** increase "
            "over the healthy reference. Exactly 5% missingness meets the boundary and "
            "raises no alert. Recovery still evaluates a repair whenever missing values are present."
        )
        if phase4 is None:
            st.error(phase4_error)
        else:
            points = phase4.assign(
                Outcome=phase4["Alert"].map({True: "Alert fired", False: "No alert"})
            )
            fig = px.scatter(
                points, x="Missingness", y="Values Imputed", color="Outcome",
                color_discrete_map={"Alert fired": "#aa3945", "No alert": "#00796f"},
                labels={"Missingness": "Injected missingness", "Values Imputed": "Values imputed"},
                title="Detection boundary and recovered values",
            )
            fig.update_layout(legend_title_text="", margin=dict(t=84))
            fig.add_vline(
                x=threshold, line_dash="dash", line_color="#64768b",
                annotation_text=f"Alert only above {threshold:.0%}", annotation_position="top right",
                annotation_xshift=8,
            )
            fig.update_xaxes(tickformat=".0%")
            fig.update_traces(marker_size=11)
            plot(fig)
            display = phase4.copy()
            before_count = display["Values Imputed"] + display["Remaining Missing"]
            display.insert(3, "Missing before imputation", before_count)
            boundary = display.loc[display["Missingness"].eq(threshold)]
            if not boundary.empty:
                before, after = st.columns(2)
                before.metric(
                    "Missing before imputation at 5%", f"{boundary.iloc[0]['Missing before imputation']:,}",
                    border=True,
                )
                after.metric(
                    "Missing after imputation at 5%", f"{boundary.iloc[0]['Remaining Missing']:,}",
                    border=True,
                )
            display["Missingness"] = display["Missingness"].map(
                lambda value: f"{value:.0%}"
            )
            display["Severity"] = display["Severity"].fillna("—")
            display = display.rename(
                columns={
                    "Alert": "Alert fired",
                    "Severity": "Diagnosed severity",
                    "Values Imputed": "Values imputed",
                    "Remaining Missing": "Missing after imputation",
                    "Verification": "Integrity check",
                }
            )
            st.dataframe(display, hide_index=True, width="stretch")
            passed = int(phase4["Verification"].eq("PASS").sum())
            st.markdown(status_badge("Pass" if passed == len(phase4) else "Fail") +
                        f" {passed}/{len(phase4)} saved integrity checks passed.")

with tab_validation:
    if tab_validation.open:
        st.subheader("Exploratory comparison across 20 masks")
        exploratory, exploratory_error = load_results(
            EXPLORATORY_PATH, {"missingness", "strategy", "metric", "score"}
        )
        if exploratory is None:
            st.error(exploratory_error)
        else:
            comparison_charts(exploratory, annotate_winner=True)
            st.write(
                "The exploratory experiment used BILL_AMT2 to test whether a related "
                "bill could reconstruct missing BILL_AMT1 values. That strategy "
                "requires a separately fitted model and an available BILL_AMT2 value. "
                "The final Phase 7 policy was scoped to two fixed-value strategies, "
                "zero and the training median, so regression is reported separately."
            )

        st.subheader("Phase 5 candidate performance and Phase 7 decisions")
        st.write(
            "Phase 5 evaluated training-median imputation with the original F1 and recall gate. "
            "Phase 7 evaluates zero first, "
            "uses median as a fallback, and also checks relative ROC-AUC loss."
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
                color_discrete_sequence=[STRATEGY_COLORS["Median"]],
                title=f"Phase 5 median imputation · {metric_name} by missingness",
            )
            healthy = plot_data.loc[plot_data["Missingness"].eq(0), metric_name]
            loss_tolerance = max_auc_loss if metric_name == "ROC-AUC" else max_f1_recall_loss
            if not healthy.empty and loss_tolerance is not None:
                fig.add_hline(
                    y=healthy.iloc[0] * (1 - loss_tolerance),
                    line_dash="dot",
                    annotation_text=(
                        f"{loss_tolerance:.1%} loss floor "
                        f"({'Phase 7 AUC reference' if metric_name == 'ROC-AUC' else 'Phase 5 gate'})"
                    ),
                    annotation_position="bottom left",
                )
            fig.update_xaxes(tickvals=sorted(plot_data["Missingness (%)"].unique()))
            plot(fig)
            if not healthy.empty:
                last = plot_data.iloc[-1]
                difference = last[metric_name] - healthy.iloc[0]
                st.caption(
                    f"At {last['Missingness (%)']:.0f}% missingness, Phase 5 median imputation "
                    f"scored {last[metric_name]:.4f} on {metric_name} "
                    f"({difference:+.4f} versus the healthy baseline)."
                )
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
            st.dataframe(
                style_decisions(summary, ["Decision"]) if "Decision" in summary else summary,
                hide_index=True, width="stretch",
                column_config=metric_format(["Accuracy", "Precision", "Recall", "F1", "ROC-AUC"]),
            )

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
                updated["AUC loss vs validation baseline (%)"] = (
                    (healthy_auc - updated["roc_auc"]) / healthy_auc * 100 if healthy_auc else pd.NA
                )
                updated["Missingness"] = updated["Missingness"].map(
                    lambda value: f"{value:.0%}"
                )
                updated["Phase 7 integrated policy"] = updated["status"].map(
                    DECISION_LABELS
                ).fillna(updated["status"])
                updated["Selected strategy"] = updated["selected_strategy"].fillna("—")
                table = updated[
                    [
                        "Missingness",
                        "Phase 5 F1/recall-only gate",
                        "Phase 7 integrated policy",
                        "Selected strategy",
                        "AUC loss vs validation baseline (%)",
                    ]
                ].copy()
                table["AUC loss vs validation baseline (%)"] = table[
                    "AUC loss vs validation baseline (%)"
                ].map(lambda value: "—" if pd.isna(value) else f"{value:.3f}%")
                st.dataframe(
                    style_decisions(table, ["Phase 5 F1/recall-only gate", "Phase 7 integrated policy"]),
                    hide_index=True, width="stretch",
                )
                abstained_levels = phase7.loc[
                    phase7["status"].eq("NO_SAFE_RECOVERY_ABSTAIN"), "missingness"
                ]
                if not abstained_levels.empty:
                    levels = ", ".join(f"{level:.0%}" for level in abstained_levels)
                    st.caption(f"The saved Phase 7 single-mask sweep abstained at {levels} missingness.")
                if robust is not None:
                    abstentions = int(robust["status"].eq("NO_SAFE_RECOVERY_ABSTAIN").sum())
                    st.caption(f"At 15% missingness, Phase 7 abstained on {abstentions}/{len(robust)} repeated masks.")

with tab_safety:
    if tab_safety.open:
        st.subheader("Recovery guardrails")
        for (metric, limit), col in zip(
            (("F1", max_f1_recall_loss), ("Recall", max_f1_recall_loss), ("ROC-AUC", max_auc_loss)),
            st.columns(3),
            strict=True,
        ):
            col.metric(
                f"Maximum relative {metric} loss",
                f"{limit:.1%}" if limit is not None else "—",
                border=True,
            )
        st.write(
            "F1 and recall measure performance at the chosen decision cutoff. "
            "They can improve while ROC-AUC falls, so the ranking check can reject "
            "a repair that passes the original two metric limits."
        )
        st.caption("The candidate must also pass data-integrity checks.")
        st.markdown(
            "- **Accept zero** when it passes every check.\n"
            "- **Accept the median fallback** when zero fails and median passes every check.\n"
            "- **Abstain** when both candidates fail."
        )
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
                color_discrete_map=OUTCOME_COLORS,
                hover_data={"Label": False},
                barmode="stack",
                category_orders={
                    "ROC-AUC loss tolerance": tolerance["ROC-AUC loss tolerance"].tolist()
                },
                title="Zero imputation outcomes by ROC-AUC tolerance",
            )
            fig.update_traces(textposition="inside", textangle=0, textfont_size=11)
            fig.update_xaxes(type="category", title_standoff=12)
            fig.update_layout(
                yaxis_title="Seed count",
                xaxis_title="Maximum relative AUC loss",
                legend_title_text="",
                margin=dict(t=92, b=68),
                height=380,
            )
            plot(fig)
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
            labels = [DECISION_LABELS[status] for status in order]
            fig = px.bar(
                x=labels, y=counts.tolist(), text=counts.tolist(), color=labels,
                color_discrete_map=OUTCOME_COLORS,
                labels={"x": "Policy outcome", "y": "Seed count"},
                title=f"Integrated policy outcomes across {len(robust)} masks",
            )
            fig.update_layout(showlegend=False)
            plot(fig)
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
                    f"At {harmful['Missingness'].iloc[0]:.0%} missingness (seed 42), "
                    f"**{len(newly_rejected)} of "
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
            safety_panels = (
                ("F1 and recall loss", ["F1", "Recall"], max_f1_recall_loss),
                ("ROC-AUC loss", ["ROC-AUC"], max_auc_loss),
            )
            for (title, metrics, limit), column in zip(safety_panels, st.columns(2)):
                with column:
                    fig = px.bar(
                        loss_data.loc[loss_data["Metric"].isin(metrics)],
                        x="Strategy", y="Relative loss", color="Metric",
                        color_discrete_map={"F1": "#2279bc", "Recall": "#10866d", "ROC-AUC": "#9266c7"},
                        barmode="group", title=title,
                    )
                    if limit is not None:
                        fig.add_hline(
                            y=limit * 100, line_dash="dash",
                            annotation_text=f"{limit:.1%} limit", annotation_position="right",
                        )
                        fig.update_layout(margin=dict(r=76))
                    fig.update_layout(showlegend=len(metrics) > 1, legend=dict(title_text=""))
                    fig.update_yaxes(ticksuffix="%")
                    fig.update_xaxes(tickangle=-30, title_text=None)
                    plot(fig)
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
            decision_columns = ["Phase 5 decision"]
            if max_auc_loss is not None:
                decision_columns.append("Current AUC guardrail")
            st.dataframe(
                style_decisions(detail, decision_columns), hide_index=True, width="stretch",
                column_config=metric_format(
                    ["F1", "Recall", "ROC-AUC", "F1 loss (%)", "Recall loss (%)", "ROC-AUC loss (%)"], 4
                ),
            )
            if max_auc_loss is not None and not newly_rejected.empty:
                worst = harmful.loc[newly_rejected.idxmax()]
                st.caption(
                    f"Among candidates newly rejected by the ROC-AUC guardrail, "
                    f"relative losses range from {newly_rejected.min():.2f}% "
                    f"to {newly_rejected.max():.2f}%. {worst['Strategy']} "
                    f"({worst['Replacement_Value']:,.0f} NTD) had the largest loss."
                )

with tab_seeds:
    if tab_seeds.open:
        if robust is not None:
            st.subheader(f"Recovery outcomes across {len(robust)} validation masks")
            counts = robust["status"].value_counts()
            for (key, label, status), column in zip(
                (
                    ("outcome-preferred", "Preferred recovery", "PREFERRED_ACCEPTED"),
                    ("outcome-fallback", "Fallback recovery", "FALLBACK_ACCEPTED"),
                    ("outcome-abstention", "Abstention", "NO_SAFE_RECOVERY_ABSTAIN"),
                ),
                st.columns(3),
                strict=True,
            ):
                count = int(counts.get(status, 0))
                outcome_card(
                    column, key, label, counts_label(count, robust), delta=f"{count / len(robust):.0%}"
                )
            st.caption("15% injected missingness, using the original integrated policy thresholds.")
        else:
            st.error(robust_error)

        st.subheader("Repeated-seed comparison", help=METRIC_HELP["CI"])
        st.write("Each point compares two candidate scores on the same validation mask at 15% missingness.")
        with st.expander("What are seeds and confidence intervals?"):
            st.write(
                "A random seed is a starting number for the random generator. "
                "With the same seed and settings, the generator masks the same rows. "
                "The study repeated the experiment on 20 masks to see how much the results "
                "depend on which rows are missing."
            )
            st.write(
                "The 95% confidence interval shows how precisely the average gap between the "
                "strategies is estimated. If we repeated the mask experiment many times, about "
                "95% of intervals made this way would contain the underlying average gap for this "
                "model and validation set. An interval entirely above zero favors the first "
                "strategy in the chart."
            )
        if paired is None:
            st.error(paired_error)
        else:
            f1_col, auc_col = st.columns(2)
            with f1_col:
                show_paired_seed_differences(paired, "F1")
            with auc_col:
                show_paired_seed_differences(paired, "ROC-AUC")
            st.caption("The shaded bands show 95% paired t intervals on one fixed validation set and model.")
            with st.expander("Candidate scores by mask"):
                st.dataframe(
                    paired, hide_index=True, width="stretch",
                    column_config=metric_format(paired.columns.drop("seed")),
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
                color_discrete_map=STRATEGY_COLORS,
                markers=True,
                title="Validation ROC-AUC by seed",
                labels={"seed": "Missingness seed"},
            )
            fig.update_layout(legend_title_text="", margin=dict(t=112), height=380)
            fig.update_xaxes(range=[auc_seeds["seed"].min(), auc_seeds["seed"].max()], dtick=1)
            fig.update_traces(cliponaxis=False)
            healthy_auc = auc_seeds["healthy_auc"].iloc[0]
            fig.add_hline(
                y=healthy_auc,
                line_dash="dash",
                line_color="#64768b",
                annotation_text="Healthy validation ROC-AUC",
                annotation_position="top left",
                annotation_yshift=3,
            )
            if max_auc_loss is not None:
                auc_floor = healthy_auc * (1 - max_auc_loss)
                fig.add_hline(
                    y=auc_floor,
                    line_dash="dot",
                    line_color="#64768b",
                    annotation_text=f"{max_auc_loss:.1%} loss floor",
                    annotation_position="bottom right",
                    annotation_xshift=-4,
                    annotation_yshift=-3,
                )
            plot(fig)
            if max_auc_loss is not None:
                zero_below = auc_seeds["zero_auc"].lt(auc_floor)
                both_below = zero_below & auc_seeds["median_auc"].lt(auc_floor)
                st.caption(
                    f"Healthy validation AUC is {healthy_auc:.4f} and the floor is {auc_floor:.4f}. "
                    f"Zero falls below the floor on {zero_below.sum()} masks. "
                    f"Both strategies fall below it on {both_below.sum()} masks."
                )

        st.subheader("Subgroup robustness")
        if subgroup_evidence is not None:
            headline_columns = st.columns(3)
            headline_columns[0].metric(
                "Accepted-zero masks with a subgroup failure",
                f"{subgroup_evidence['affected_accepted_zero_masks']}/"
                f"{subgroup_evidence['accepted_zero_masks']}",
                border=True,
            )
            headline_columns[1].metric(
                "Zero masks passing every subgroup",
                f"{subgroup_evidence['masks_passing_all_groups']['zero']}/"
                f"{subgroup_evidence['total_masks']}",
                border=True,
            )
            headline_columns[2].metric(
                "Median masks passing every subgroup",
                f"{subgroup_evidence['masks_passing_all_groups']['median']}/"
                f"{subgroup_evidence['total_masks']}",
                border=True,
            )
            failure_counts = subgroup_evidence["failure_counts"]
            failures = [
                f"{check} ({count})"
                for check, count in failure_counts.items()
                if count
            ]
            st.caption(
                "Subgroup failures among the overall zero-accepted masks: "
                f"{', '.join(failures) if failures else 'none'}. "
                f"F1 failures: {failure_counts['F1']}; "
                f"recall failures: {failure_counts['Recall']}."
            )
        else:
            st.error(
                subgroup_seed_error
                or subgroup_summary_error
                or robust_error
                or constants_error
                or "Subgroup outcome counts could not be calculated."
            )

        if subgroup_summary is None:
            st.error(subgroup_summary_error)
        else:
            severity = st.radio(
                "Missingness severity",
                options=(0.15, 0.30),
                format_func=lambda value: f"{value:.0%}",
                horizontal=True,
                key="subgroup_severity",
            )
            severity_summary = subgroup_summary.loc[
                subgroup_summary["severity"].eq(severity)
            ]
            if severity_summary.empty:
                st.warning(f"No subgroup summary is available at {severity:.0%}.")
            else:
                chart_data = severity_summary.copy()
                chart_data["strategy"] = chart_data["strategy"].map({
                    "zero": "Zero imputation",
                    "median": "Median imputation",
                })
                fig = px.bar(
                    chart_data,
                    x="group",
                    y="mean_roc_auc_loss_pct",
                    color="strategy",
                    barmode="group",
                    color_discrete_map={
                        "Zero imputation": STRATEGY_COLORS["Zero imputation"],
                        "Median imputation": STRATEGY_COLORS["Median imputation"],
                    },
                    labels={
                        "group": "Validation subgroup",
                        "mean_roc_auc_loss_pct": "Mean ROC-AUC loss (%)",
                        "strategy": "Strategy",
                    },
                    title=f"Mean subgroup ROC-AUC loss · {severity:.0%} missingness",
                )
                fig.update_layout(legend_title_text="")
                if max_auc_loss is not None:
                    fig.add_hline(
                        y=max_auc_loss * 100,
                        line_dash="dot",
                        line_color="#64768b",
                        annotation_text=f"{max_auc_loss:.1%} loss limit",
                        annotation_position="top left",
                    )
                plot(fig)

                if subgroup_evidence is not None:
                    total_masks = subgroup_evidence["total_masks"]
                elif robust is not None:
                    total_masks = int(
                        robust.loc[
                            robust["missingness"].eq(0.15), "seed"
                        ].nunique()
                    )
                elif subgroup_seed_results is not None:
                    total_masks = int(
                        subgroup_seed_results.loc[
                            subgroup_seed_results["severity"].eq(severity),
                            "seed",
                        ].nunique()
                    )
                else:
                    total_masks = None
                table = severity_summary[
                    ["group", "n_rows", "n_defaults", "healthy_roc_auc"]
                ].drop_duplicates("group").rename(
                    columns={
                        "group": "Group",
                        "n_rows": "Rows",
                        "n_defaults": "Defaults",
                        "healthy_roc_auc": "Healthy ROC-AUC",
                    }
                )
                for strategy, label in (
                    ("zero", "Zero"),
                    ("median", "Median"),
                ):
                    strategy_table = severity_summary.loc[
                        severity_summary["strategy"].eq(strategy),
                        [
                            "group", "mean_f1_loss_pct",
                            "mean_recall_loss_pct", "mean_roc_auc_loss_pct",
                            "masks_passing_all_checks",
                        ],
                    ].copy().rename(
                        columns={
                            "group": "Group",
                            "mean_f1_loss_pct": f"{label} mean F1 loss (%)",
                            "mean_recall_loss_pct": (
                                f"{label} mean recall loss (%)"
                            ),
                            "mean_roc_auc_loss_pct": (
                                f"{label} mean ROC-AUC loss (%)"
                            ),
                            "masks_passing_all_checks": (
                                f"{label} masks passing all checks"
                            ),
                        }
                    )
                    pass_column = f"{label} masks passing all checks"
                    strategy_table[pass_column] = strategy_table[
                        pass_column
                    ].map(
                        lambda count: (
                            f"{int(count)}/{total_masks}"
                            if total_masks else f"{int(count)}/—"
                        )
                    )
                    table = table.merge(
                        strategy_table, on="Group", how="left",
                        validate="one_to_one",
                    )
                display_columns = [
                    "Group", "Rows", "Defaults", "Healthy ROC-AUC",
                    "Zero mean F1 loss (%)", "Zero mean recall loss (%)",
                    "Zero mean ROC-AUC loss (%)",
                    "Zero masks passing all checks",
                    "Median mean F1 loss (%)", "Median mean recall loss (%)",
                    "Median mean ROC-AUC loss (%)",
                    "Median masks passing all checks",
                ]
                table = table[display_columns]
                metric_columns = [
                    column for column in display_columns
                    if "loss (%)" in column or column == "Healthy ROC-AUC"
                ]
                st.dataframe(
                    table,
                    hide_index=True,
                    width="stretch",
                    column_config={
                        "Rows": st.column_config.NumberColumn(format="%d"),
                        "Defaults": st.column_config.NumberColumn(format="%d"),
                        **metric_format(metric_columns, precision=2),
                    },
                )

        if subgroup_exclusions is None:
            st.error(subgroup_exclusions_error)
        elif subgroup_exclusions.empty:
            st.caption("No validation subgroups were excluded.")
        else:
            excluded = "; ".join(
                f"{row.group} ({int(row.n_rows)} rows: {row.reason})"
                for row in subgroup_exclusions.itertuples(index=False)
            )
            st.caption(f"Excluded groups: {excluded}.")
        auc_limit_caption = (
            f"{max_auc_loss:.1%}" if max_auc_loss is not None
            else "configured"
        )
        smallest_group_rows = (
            int(subgroup_summary["n_rows"].min())
            if subgroup_summary is not None else None
        )
        group_size_caption = (
            f"a {smallest_group_rows:,}-row group"
            if smallest_group_rows is not None else "a small subgroup"
        )
        st.caption(
            "Smaller groups have noisier ROC-AUC, so the "
            f"{auc_limit_caption} limit set on {DATASET_SPLIT['Validation']:,} "
            f"validation rows is strict for {group_size_caption}. Treat this as "
            "evidence that aggregate checks can hide subgroup-level ranking losses, "
            "not proof that a specific group is harmed."
        )

with tab_test:
    if tab_test.open:
        st.subheader("Held-out test")
        st.write(
            "The test uses a separate partition for one final check after strategy order and "
            "safety thresholds were fixed on validation."
        )
        with st.expander("What does the retrospective safety audit show?"):
            st.write(
                "Recovery selection on validation tries zero, then median if needed, and can abstain. "
                "The held-out audit scores both frozen candidates independently, using test labels "
                "to record whether each candidate would pass. The audit does not select a repair."
            )
        if final is None:
            st.error(final_error)
        else:
            df = final.sort_values("missingness").copy()
            df["Missingness (%)"] = (df["missingness"] * 100).round().astype(int)
            severities = sorted(df["Missingness (%)"].unique())
            scores = df.melt(
                id_vars=["strategy", "missingness"], value_vars=["f1", "roc_auc"],
                var_name="metric", value_name="score",
            )
            scores["metric"] = scores["metric"].map({"f1": "F1", "roc_auc": "ROC-AUC"})
            healthy = df.loc[df["missingness"].eq(0)]
            floors = {}
            if not healthy.empty:
                baseline = healthy.iloc[0]
                st.subheader("Healthy test baseline")
                st.caption("Scores on the complete test split. The Overview shows the separate validation baseline.")
                for (metric, source), column in zip(
                    (("F1", "f1"), ("Recall", "recall"), ("ROC-AUC", "roc_auc")),
                    st.columns(3),
                    strict=True,
                ):
                    column.metric(metric, f"{baseline[source]:.4f}", help=METRIC_HELP[metric], border=True)
                for metric, source, tolerance in (
                    ("F1", "f1", max_f1_recall_loss), ("ROC-AUC", "roc_auc", max_auc_loss)
                ):
                    if tolerance is not None:
                        floors[metric] = (baseline[source] * (1 - tolerance), tolerance)
                tradeoff = df.loc[
                    df["missingness"].gt(0)
                    & df["strategy"].eq("Zero imputation")
                    & df["f1"].gt(baseline["f1"])
                    & df["roc_auc"].lt(baseline["roc_auc"])
                ]
                if not tradeoff.empty:
                    example = tradeoff.iloc[-1]
                    st.info(
                        f"At {example['missingness']:.0%} missingness, zero imputation raises "
                        f"F1 from {baseline['f1']:.4f} to {example['f1']:.4f} while ROC-AUC "
                        f"falls from {baseline['roc_auc']:.4f} to {example['roc_auc']:.4f}. "
                        "Decisions at the fixed cutoff improved while the model's overall ranking worsened."
                    )
            st.subheader("Candidate performance on the test split")
            comparison_charts(scores, floors=floors)
            st.caption("Held-out safety floors are relative to the healthy test scores.")
            threshold_details = st.expander(
                "How the classification cutoff affects precision and recall",
                key="classification_cutoff",
                on_change="rerun",
            )
            if threshold_details.open:
                with threshold_details:
                    show_figure(
                        "08-classification-thresholds.svg",
                        "Precision and recall trade off as the classification cutoff changes.",
                    )
            severity = st.select_slider(
                "Inspect retrospective verdicts",
                options=severities,
                value=severities[-1],
                format_func=lambda value: f"{value}%",
                help="Both candidates are scored on the test split at this missingness level.",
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
            st.dataframe(
                style_decisions(display, ["Post-hoc safety decision"]), hide_index=True,
                width="stretch", column_config=metric_format(["F1", "Recall", "ROC-AUC"]),
            )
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
    if tab_repro.open:
        st.subheader("Reproducibility evidence")
        st.write(
            "Reproducibility means getting the same decisions or scores when the experiment "
            "is repeated with the same data, settings, and missingness masks."
        )
        notebook_col, cloud_col = st.columns(2)
        with notebook_col:
            st.subheader("Notebook vs. standalone pipeline")
            if comparison is not None:
                matched = int(
                    comparison["matches"].astype(str).str.lower().eq("true").sum()
                )
                st.metric("Matching integrated decisions", f"{matched}/{len(comparison)}", border=True)
                st.caption("One policy decision per validation mask at 15% missingness.")
            else:
                st.error(comparison_error)
        with cloud_col:
            st.subheader("Local vs. Google Cloud")
            if local is not None and cloud is not None:
                cloud_matches = local.equals(cloud)
                st.metric("Saved result tables", "Exact match" if cloud_matches else "Differ", border=True)
                if cloud_matches:
                    st.caption(
                        f"All {len(local)} severity rows match after CSV parsing. "
                        "This cross-environment check used the earlier median-only workflow."
                    )
            else:
                st.error(local_error or cloud_error)

        if phase6 is None:
            st.error(phase6_error)
        else:
            with st.expander("Phase 6 score comparison by severity"):
                max_f1_difference = (phase6["Original F1"] - phase6["Reproduced F1"]).abs().max()
                max_auc_difference = (
                    phase6["Original ROC-AUC"] - phase6["Reproduced ROC-AUC"]
                ).abs().max()
                p1, p2 = st.columns(2)
                p1.metric("Max absolute F1 difference", f"{max_f1_difference:.6f}", border=True)
                p2.metric("Max absolute ROC-AUC difference", f"{max_auc_difference:.6f}", border=True)
                display = phase6.copy()
                display["Missingness"] = display["Missingness"].map(lambda rate: f"{rate:.0%}")
                display["F1 Difference"] = display["F1 Difference"].round(6)
                st.dataframe(
                    display, hide_index=True, width="stretch",
                    column_config=metric_format(display.columns.drop("Missingness")),
                )
        with st.expander("Python and package versions"):
            # Historical versions are recorded in the cross-environment report.
            recorded_packages = {
                "numpy": "2.3.4", "pandas": "2.2.3", "scikit-learn": "1.8.0",
                "scipy": "1.16.3", "xlrd": "2.0.2",
            }
            rows = [("Python", "3.12.14", "3.12.16", python_version())]
            rows.extend(
                (package, recorded, f"{recorded} specified", runtime_version(package))
                for package, recorded in recorded_packages.items()
            )
            rows.extend((package, "—", "—", runtime_version(package)) for package in ("streamlit", "plotly"))
            st.dataframe(pd.DataFrame(
                rows, columns=["Component", "Local experiment", "Cloud experiment", "Running dashboard"],
            ), hide_index=True, width="stretch")
            st.link_button(
                "Cross-environment report",
                f"{GITHUB}/blob/main/docs/Cross_environment_reproducibility_report.md",
            )

        with st.expander("Reproduce the experiments from GitHub"):
            st.write("Use Python 3.12 and run these commands from a terminal.")
            st.code(
                """git clone https://github.com/divyakapoor23/SHML.git
cd SHML
python -m pip install -r requirements-core.txt
python -m src.run_pipeline
python -m src.run_robustness
python -m src.run_subgroups
python -m src.run_final_test
python -m unittest src.test_pipeline -v
python -m unittest discover -s tests -v""",
                language="bash",
            )
            st.link_button("GitHub reproduction instructions", f"{GITHUB}#13-running-the-project")

        st.info(
            f"H6 is Partially supported. {h6_evidence_text} "
            "The `research/bill_amt1/05_subgroup_robustness.ipynb` was an earlier "
            "preliminary analysis."
        )

st.divider()
with st.expander("Study scope and limitations"):
    st.write(
        "The experiments simulate missing completely at random (MCAR) by masking one billing feature. "
        "The study evaluates offline safety decisions and leaves production monitoring, deployment, "
        "persistent rollback, and recovery from an untreated degraded baseline open."
    )
st.caption("Divya Kapoor · Indiana University, Indianapolis · MS Applied Data Science")
