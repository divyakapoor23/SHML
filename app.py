"""Interactive dashboard for the saved SHML experiments."""

import pandas as pd
import plotly.express as px
import streamlit as st


from dashboard.components import (
    DECISION_LABELS, GITHUB, OUTCOME_COLORS, RESEARCH_PAPER, STRATEGY_COLORS, metric_format,
    comparison_charts, paired_summary, plot, show_figure, show_paired_seed_differences,
    show_workflow, status_badge, style_decisions,
)
from dashboard.results import (
    ROOT, RESULTS, load_experiment_constants, load_paired_candidates, load_results,
)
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

EXPLORATORY_PATH = RESULTS / "research" / "bill_amt1" / "strategy_comparison_means.csv"

CONSTANTS_PATH = RESULTS / "bill_amt1" / "experiment_constants.json"

st.set_page_config(page_title="SHML Experimental Dashboard", layout="wide")
st.html(str(ROOT / "dashboard" / "styles.css"))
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

def counts_label(count, data):
    return f"{count}/{len(data)}" if data is not None else "—"


paired_error = repeated_error or auc_error or robust_error
paired = None
if paired_error is None:
    paired, paired_error = load_paired_candidates(repeated, auc_seeds, robust)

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
        with st.container(horizontal=True):
            st.link_button("GitHub repository", GITHUB)
            st.link_button("Project research report", f"{GITHUB}/blob/main/docs/report.md")
            st.link_button("Background paper · NeurIPS 2024", RESEARCH_PAPER)

        st.subheader("Recovery outcomes at 15% missingness")
        outcomes = robust["status"].value_counts() if robust is not None else pd.Series(dtype=int)
        preferred = int(outcomes.get("PREFERRED_ACCEPTED", 0))
        fallback = int(outcomes.get("FALLBACK_ACCEPTED", 0))
        abstain = int(outcomes.get("NO_SAFE_RECOVERY_ABSTAIN", 0))
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Preferred accepted", counts_label(preferred, robust), border=True,
                  help="Zero imputation passed all integrated safety checks.")
        c2.metric("Integrated accepted", counts_label(preferred + fallback, robust), border=True,
                  help="Zero acceptances plus median fallbacks.")
        c3.metric("Median fallback", counts_label(fallback, robust), border=True)
        c4.metric("Abstained", counts_label(abstain, robust), border=True)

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
        show_workflow()
        st.image(
            str(ROOT / "docs" / "figures" / "mermaid-diagram-2026-12-10-190053.png"),
            caption=(
                "Recovery decision flow. The policy accepts zero if it passes, "
                "checks median as a fallback, and abstains if both fail."
            ),
            width=420,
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

with tab_simulator:
    if tab_simulator.open:
        from dashboard.simulator import show_simulator

        show_simulator(constants)

with tab_data:
    if tab_data.open:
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
    if tab_detection.open:
        st.subheader("Phase 4 detection and diagnosis")
        threshold = 0.05
        st.write(f"An alert fires when missingness exceeds the healthy reference by more than {threshold:.0%}.")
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
            fig.add_vline(
                x=threshold, line_dash="dash", line_color="#64768b",
                annotation_text=f"{threshold:.0%} detection threshold", annotation_position="top right",
            )
            fig.update_xaxes(tickformat=".0%")
            fig.update_traces(marker_size=11)
            plot(fig)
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
            st.caption(
                "Mean validation scores from the exploratory notebook. "
                "Phase 7 recovery selection evaluates zero and median."
            )

        st.subheader("Phase 5 candidate performance and Phase 7 decisions")
        st.write(
            "Phase 5 used the original F1 and recall gate. Phase 7 evaluates zero first, "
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
                color_discrete_sequence=[STRATEGY_COLORS["Zero"]],
                title=f"Phase 5 candidate {metric_name} by injected missingness",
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
            plot(fig)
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
            fig.update_xaxes(type="category")
            fig.update_layout(yaxis_title="Seed count", xaxis_title="Maximum relative AUC loss")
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
                        color_discrete_map={"F1": "#166aaf", "Recall": "#00796f", "ROC-AUC": "#7a4db4"},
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
        st.subheader("Repeated-seed comparison")
        st.write("Each point compares two candidate scores on the same validation mask at 15% missingness.")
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
            plot(fig)
            if max_auc_loss is not None:
                zero_below = auc_seeds["zero_auc"].lt(auc_floor)
                both_below = zero_below & auc_seeds["median_auc"].lt(auc_floor)
                st.caption(
                    f"Healthy validation AUC is {healthy_auc:.4f} and the floor is {auc_floor:.4f}. "
                    f"Zero falls below the floor on {zero_below.sum()} masks. "
                    f"Both strategies fall below it on {both_below.sum()} masks."
                )

with tab_test:
    if tab_test.open:
        st.subheader("Held-out test: candidate performance")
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
                for metric, column, tolerance in (
                    ("F1", "f1", max_f1_recall_loss), ("ROC-AUC", "roc_auc", max_auc_loss)
                ):
                    if tolerance is not None:
                        floors[metric] = (healthy[column].iloc[0] * (1 - tolerance), tolerance)
            comparison_charts(scores, floors=floors)
            st.caption("Held-out safety floors are relative to the healthy test scores.")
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
            p1.metric("Max absolute F1 difference", f"{max_f1_difference:.6f}", border=True)
            p2.metric("Max absolute ROC-AUC difference", f"{max_auc_difference:.6f}", border=True)
            display = phase6.copy()
            display["Missingness"] = display["Missingness"].map(lambda rate: f"{rate:.0%}")
            display["F1 Difference"] = display["F1 Difference"].round(6)
            st.dataframe(
                display, hide_index=True, width="stretch",
                column_config=metric_format(display.columns.drop("Missingness")),
            )

        if local is not None and cloud is not None:
            cloud_matches = local.equals(cloud)
            if cloud_matches:
                st.markdown(
                    f"{status_badge('Pass')} Local and cloud result tables match after CSV parsing."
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
