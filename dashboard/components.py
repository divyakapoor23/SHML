"""Shared Streamlit presentation and chart conventions."""

import pandas as pd
import plotly.express as px
import streamlit as st
from scipy.stats import sem, t

from dashboard.results import ROOT

FIGURES = ROOT / "docs" / "figures"
GITHUB = "https://github.com/divyakapoor23/SHML"
RESEARCH_PAPER = (
    "https://papers.nips.cc/paper_files/paper/2024/hash/"
    "4a86ec12e94ef1fe306362e7bdcd5894-Abstract-Conference.html"
)

STRATEGY_COLORS = {
    "Zero": "#166aaf",
    "Median": "#00796f",
    "Regression": "#7a4db4",
    "Zero imputation": "#166aaf",
    "Median imputation": "#00796f",
    "Regression imputation": "#7a4db4",
}
OUTCOME_COLORS = {
    "Accept": "#00796f",
    "Accepted": "#00796f",
    "Preferred accepted": "#00796f",
    "Median fallback": "#9a610c",
    "Abstain": "#aa3945",
    "Reject": "#aa3945",
    "Rejected": "#aa3945",
}
DECISION_LABELS = {
    "NO_REPAIR_NEEDED": "No repair needed",
    "PREFERRED_ACCEPTED": "Preferred accepted",
    "FALLBACK_ACCEPTED": "Median fallback",
    "NO_SAFE_RECOVERY_ABSTAIN": "Abstain",
}

BADGE_COLORS = {
    "accept": "green",
    "accepted": "green",
    "preferred accepted": "green",
    "pass": "green",
    "median fallback": "orange",
    "alert fired": "orange",
    "abstain": "red",
    "reject": "red",
    "rejected": "red",
    "fail": "red",
}
CELL_COLORS = {
    "green": "#e0f2ed; color: #06564f",
    "orange": "#fff0d9; color: #784603",
    "red": "#fae5e8; color: #8b2936",
}


def status_badge(label):
    return f":{BADGE_COLORS.get(label.lower(), 'blue')}-badge[{label}]"


def style_decisions(data, columns):
    def color(value):
        css = CELL_COLORS.get(BADGE_COLORS.get(str(value).lower()))
        return f"background-color: {css}; font-weight: bold" if css else ""

    return data.style.map(color, subset=columns)


def metric_format(columns, precision=6):
    return {
        column: st.column_config.NumberColumn(format=f"%.{precision}f")
        for column in columns
    }


def plot(fig):
    fig.update_layout(
        font=dict(family="Arial, sans-serif", size=13, color="#24384e"),
        height=350,
        margin=dict(t=72, b=52, l=52, r=24) | {
            key: value for key, value in fig.layout.margin.to_plotly_json().items()
            if value is not None
        },
        paper_bgcolor="#ffffff",
        plot_bgcolor="#ffffff",
        colorway=["#166aaf", "#00796f", "#7a4db4", "#9a610c", "#aa3945"],
        title=dict(font_size=16, x=0.02, xanchor="left"),
        legend=dict(orientation="h", x=0, y=1.02, yanchor="bottom"),
    )
    fig.update_xaxes(gridcolor="#edf1f5", automargin=True)
    fig.update_yaxes(gridcolor="#edf1f5", automargin=True)
    st.plotly_chart(fig, theme=None, width="stretch", config={"displaylogo": False})


def show_figure(filename, caption):
    path = FIGURES / filename
    if not path.is_file():
        st.warning(f"Missing figure `{path.relative_to(ROOT)}`.")
        return
    st.image(str(path), width="stretch", caption=caption)


def show_workflow():
    st.subheader("System architecture")
    st.html(
        """
        <ol class="shml-flow" aria-label="SHML recovery workflow">
          <li><strong>Inject missingness</strong>Mask BILL_AMT1 in a copy of the validation data.</li>
          <li><strong>Detect &amp; diagnose</strong>Measure missingness and classify its severity.</li>
          <li><strong>Score candidates</strong>Evaluate zero imputation and the training-median fallback.</li>
          <li><strong>Apply safety gates</strong>Accept zero, select the fallback, or abstain.</li>
        </ol>
        """
    )
    st.caption("The held-out test independently audits the two frozen strategies.")


def paired_summary(differences):
    mean = differences.mean()
    margin = t.ppf(0.975, len(differences) - 1) * sem(differences)
    return int(differences.gt(0).sum()), len(differences), mean, mean - margin, mean + margin


def show_paired_seed_differences(paired, metric):
    first, second, color = (
        ("Zero", "Median", STRATEGY_COLORS["Zero"])
        if metric == "F1" else ("Median", "Zero", STRATEGY_COLORS["Median"])
    )
    data = paired[["seed", f"{first} {metric}", f"{second} {metric}"]].rename(
        columns={f"{first} {metric}": first, f"{second} {metric}": second}
    )
    difference_label = f"{metric} difference ({first} − {second})"
    differences = data[first] - data[second]
    data[difference_label] = differences
    wins, n, mean, low, high = paired_summary(differences)
    st.markdown(f"**{metric} · {first} vs. {second}**")
    st.write(
        f"{first} wins on **{wins}/{n}** masks. "
        f"Mean **{mean:+.5f}** · 95% CI **[{low:.5f}, {high:.5f}]**"
    )
    fig = px.scatter(
        data, x=difference_label, y="seed", hover_data={first: ":.6f", second: ":.6f"},
        labels={"seed": "Missingness seed"},
    )
    fig.update_traces(cliponaxis=False, marker_color=color)
    fig.add_vrect(x0=low, x1=high, fillcolor=color, opacity=0.15, line_width=0)
    fig.add_vline(x=mean, line_color=color)
    fig.add_vline(x=0, line_dash="dash", line_color="#64768b")
    fig.add_annotation(
        x=mean, y=1.015, yref="paper", text="95% CI above zero" if low > 0 else
        "95% CI below zero" if high < 0 else "95% CI includes zero",
        showarrow=False, xanchor="left" if mean <= 0 else "right", yanchor="bottom",
    )
    fig.update_yaxes(range=[data["seed"].min(), data["seed"].max()], dtick=1)
    plot(fig)


def comparison_charts(data, *, floors=None, annotate_winner=False):
    """Render F1 and ROC-AUC from long-form strategy-by-severity scores."""
    for metric, column in zip(("F1", "ROC-AUC"), st.columns(2)):
        with column:
            scores = data.loc[data["metric"].eq(metric)].sort_values("missingness")
            fig = px.line(
                scores, x="missingness", y="score", color="strategy", markers=True,
                color_discrete_map=STRATEGY_COLORS,
                labels={"missingness": "Injected missingness", "score": metric, "strategy": "Strategy"},
                title=metric,
            )
            fig.update_xaxes(tickvals=sorted(scores["missingness"].unique()), tickformat=".0%")
            fig.update_yaxes(tickformat=".3f")
            fig.update_layout(legend=dict(title_text=""))
            if floors and metric in floors:
                value, threshold = floors[metric]
                fig.add_hline(
                    y=value, line_dash="dot", line_color="#697b91",
                    annotation_text=f"{threshold:.1%} loss limit", annotation_position="bottom left",
                )
            if annotate_winner and not scores.empty:
                last = scores.loc[scores["missingness"].eq(scores["missingness"].max())]
                winner = last.loc[last["score"].idxmax()]
                fig.add_annotation(
                    x=winner["missingness"], y=winner["score"], text=f"{winner['strategy']} leads",
                    showarrow=True, ax=-64, ay=24,
                    arrowcolor=STRATEGY_COLORS[winner["strategy"]],
                    bgcolor="#ffffff",
                )
            plot(fig)
