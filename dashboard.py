
from pathlib import Path
import re

import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go


st.set_page_config(
    page_title="FruitAI Research Lab",
    page_icon="🍎",
    layout="wide",
    initial_sidebar_state="expanded"
)

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
EXPERIMENT = RESULTS / "final_experiment"

GROUPS = {
    "A": "A | Penalty -5",
    "B": "B | Penalty -10",
    "C": "C | Penalty -20",
    "D": "D | Penalty -50",
    "E": "E | Dynamic Penalty"
}

COLORS = {
    "A": "#64748b",
    "B": "#38bdf8",
    "C": "#818cf8",
    "D": "#f59e0b",
    "E": "#22c55e"
}

METRICS = {
    "score": "Game Score",
    "survival_seconds": "Survival Time (s)",
    "fruit_catch_rate": "Fruit Catch Rate (%)",
    "trash_avoid_rate": "Trash Avoidance (%)",
    "completed": "Completion Rate (%)",
    "level": "Difficulty Level"
}

RATE_METRICS = [
    "fruit_catch_rate",
    "trash_avoid_rate",
    "completed"
]

st.markdown("""
<style>
    .block-container {
        padding-top: 2rem;
        padding-bottom: 3rem;
    }

    [data-testid="stMetric"] {
        background: rgba(100, 116, 139, 0.08);
        border: 1px solid rgba(148, 163, 184, 0.2);
        padding: 18px;
        border-radius: 12px;
    }

    [data-testid="stMetricValue"] {
        font-size: 30px;
    }
</style>
""", unsafe_allow_html=True)


@st.cache_data
def load_results(path, modified):
    return pd.read_csv(path)


def load_csv(path):
    return load_results(
        str(path),
        path.stat().st_mtime
    )


def convert_metric(df, metric):

    data = df.copy()

    if metric in RATE_METRICS:
        data[metric] = data[metric].astype(float) * 100

    return data


def style_chart(fig):

    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=30, r=30, t=60, b=30),
        legend_title_text="Reward Group",
        font=dict(size=13)
    )

    return fig


def show_chart(fig):
    st.plotly_chart(
        style_chart(fig),
        use_container_width=True
    )


required_files = [
    EXPERIMENT / "all_results.csv",
    EXPERIMENT / "seed_summary.csv"
]

for path in required_files:

    if not path.exists():

        st.error(f"Missing file: {path}")

        st.stop()


all_data = load_csv(
    EXPERIMENT / "all_results.csv"
)

seed_data = load_csv(
    EXPERIMENT / "seed_summary.csv"
)

st.sidebar.title("🍎 FruitAI")

st.sidebar.caption(
    "Deep Reinforcement Learning Research"
)

page = st.sidebar.radio(
    "Navigation",
    [
        "Overview",
        "Performance Analysis",
        "Scenario Analysis",
        "Learning Curves",
        "Statistical Analysis"
    ]
)

st.sidebar.divider()

selected_groups = st.sidebar.multiselect(
    "Reward Groups",
    options=list(GROUPS.keys()),
    default=list(GROUPS.keys()),
    format_func=lambda x: GROUPS[x]
)

selected_seeds = st.sidebar.multiselect(
    "Training Seeds",
    options=sorted(
        seed_data["training_seed"].unique()
    ),
    default=sorted(
        seed_data["training_seed"].unique()
    )
)

selected_scenarios = st.sidebar.multiselect(
    "Test Scenarios",
    options=sorted(
        seed_data["scenario"].unique()
    ),
    default=sorted(
        seed_data["scenario"].unique()
    )
)

if (
    not selected_groups
    or not selected_seeds
    or not selected_scenarios
):

    st.warning("Select at least one option in each filter.")

    st.stop()


filtered = all_data[
    all_data["group"].isin(selected_groups)
    & all_data["training_seed"].isin(selected_seeds)
    & all_data["scenario"].isin(selected_scenarios)
].copy()

filtered_seeds = seed_data[
    seed_data["group"].isin(selected_groups)
    & seed_data["training_seed"].isin(selected_seeds)
    & seed_data["scenario"].isin(selected_scenarios)
].copy()

model_means = filtered_seeds.groupby(
    ["group", "training_seed"]
)[list(METRICS.keys())].mean().reset_index()

group_means = model_means.groupby(
    "group"
)[list(METRICS.keys())].mean().reset_index()


st.title("FruitAI Research Lab")

st.caption(
    "Investigation of Reward and Penalty Mechanisms "
    "in Dynamic Game Environments"
)

st.divider()


# ==========================================
# OVERVIEW
# ==========================================

if page == "Overview":

    st.subheader("Experiment Overview")

    unique_models = all_data[
        ["group", "training_seed", "training_steps"]
    ].drop_duplicates()

    total_steps = unique_models[
        "training_steps"
    ].sum()

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Training Steps",
        f"{total_steps / 1000000:.0f}M"
    )

    c2.metric(
        "Trained Models",
        len(unique_models)
    )

    c3.metric(
        "Evaluation Games",
        f"{len(all_data):,}"
    )

    c4.metric(
        "Test Scenarios",
        all_data["scenario"].nunique()
    )

    st.subheader("Selected Experiment Results")

    best_score = group_means.loc[
        group_means["score"].idxmax()
    ]

    best_survival = group_means.loc[
        group_means["survival_seconds"].idxmax()
    ]

    best_avoidance = group_means.loc[
        group_means["trash_avoid_rate"].idxmax()
    ]

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Best Average Score",
        f"{best_score['score']:.2f}",
        f"Group {best_score['group']}"
    )

    c2.metric(
        "Best Survival Time",
        f"{best_survival['survival_seconds']:.2f}s",
        f"Group {best_survival['group']}"
    )

    c3.metric(
        "Best Trash Avoidance",
        f"{best_avoidance['trash_avoid_rate'] * 100:.2f}%",
        f"Group {best_avoidance['group']}"
    )

    left, right = st.columns(2)

    with left:

        fig = px.bar(
            group_means,
            x="group",
            y="score",
            color="group",
            color_discrete_map=COLORS,
            text_auto=".2f",
            title="Average Game Score"
        )

        show_chart(fig)

    with right:

        fig = px.bar(
            group_means,
            x="group",
            y="survival_seconds",
            color="group",
            color_discrete_map=COLORS,
            text_auto=".2f",
            title="Average Survival Time"
        )

        show_chart(fig)

    st.subheader("Reward Mechanisms")

    reward_table = pd.DataFrame({
        "Group": ["A", "B", "C", "D", "E"],
        "Mechanism": [
            "Fixed",
            "Fixed",
            "Fixed",
            "Fixed",
            "Dynamic"
        ],
        "Trash Penalty": [
            "-5",
            "-10",
            "-20",
            "-50",
            "Life and difficulty dependent"
        ]
    })

    st.dataframe(
        reward_table,
        use_container_width=True,
        hide_index=True
    )

    st.latex(
        r"P_E=-10(4-L)(1+0.1(d-1))"
    )

    st.caption(
        "L: remaining lives before collision, "
        "d: current difficulty level."
    )

    st.subheader("Neural Network Architecture")

    st.code(
        "Input (101)\n"
        "    |\n"
        "Dense (128) + ReLU\n"
        "    |\n"
        "Dense (128) + ReLU\n"
        "    |\n"
        "Output (3 Q-values)",
        language="text"
    )

    st.caption(
        "Algorithm: DQN | Optimizer: Adam | "
        "Learning Rate: 0.0003"
    )


# ==========================================
# PERFORMANCE ANALYSIS
# ==========================================

elif page == "Performance Analysis":

    st.subheader("Reward Group Comparison")

    metric = st.selectbox(
        "Performance Metric",
        options=list(METRICS.keys()),
        format_func=lambda x: METRICS[x]
    )

    data = convert_metric(group_means, metric)

    fig = px.bar(
        data,
        x="group",
        y=metric,
        color="group",
        color_discrete_map=COLORS,
        text_auto=".2f",
        labels={metric: METRICS[metric]},
        title="Average Group Performance"
    )

    show_chart(fig)

    st.subheader("Independent Model Comparison")

    data = convert_metric(model_means, metric)

    data["Seed"] = data[
        "training_seed"
    ].astype(str)

    fig = px.bar(
        data,
        x="group",
        y=metric,
        color="Seed",
        barmode="group",
        text_auto=".2f",
        labels={metric: METRICS[metric]}
    )

    show_chart(fig)

    st.subheader("Episode Performance Distribution")

    data = convert_metric(filtered, metric)

    fig = px.box(
        data,
        x="group",
        y=metric,
        color="group",
        color_discrete_map=COLORS,
        points="outliers",
        labels={metric: METRICS[metric]}
    )

    show_chart(fig)

    st.caption(
        "Episode distributions are descriptive. "
        "Episodes are not independent training runs."
    )

    st.subheader("Fixed Penalty Response")

    fixed = group_means[
        group_means["group"].isin(["A", "B", "C", "D"])
    ].copy()

    fixed["Penalty Magnitude"] = fixed[
        "group"
    ].map({
        "A": 5,
        "B": 10,
        "C": 20,
        "D": 50
    })

    fixed = convert_metric(fixed, metric)

    fig = px.line(
        fixed.sort_values("Penalty Magnitude"),
        x="Penalty Magnitude",
        y=metric,
        markers=True,
        labels={metric: METRICS[metric]}
    )

    show_chart(fig)

    st.subheader("Performance Table")

    table = group_means.copy()

    for col in RATE_METRICS:
        table[col] *= 100

    st.dataframe(
        table.round(2),
        use_container_width=True,
        hide_index=True
    )


# ==========================================
# SCENARIO ANALYSIS
# ==========================================

elif page == "Scenario Analysis":

    st.subheader("Generalization Performance")

    metric = st.selectbox(
        "Scenario Metric",
        options=list(METRICS.keys()),
        format_func=lambda x: METRICS[x]
    )

    scenario_data = filtered_seeds.groupby(
        ["scenario", "group"]
    )[metric].mean().reset_index()

    scenario_data = convert_metric(
        scenario_data,
        metric
    )

    matrix = scenario_data.pivot(
        index="scenario",
        columns="group",
        values=metric
    )

    fig = px.imshow(
        matrix,
        text_auto=".2f",
        aspect="auto",
        color_continuous_scale="Viridis",
        title=METRICS[metric]
    )

    show_chart(fig)

    fig = px.bar(
        scenario_data,
        x="scenario",
        y=metric,
        color="group",
        color_discrete_map=COLORS,
        barmode="group",
        labels={metric: METRICS[metric]},
        title="Cross-Scenario Comparison"
    )

    show_chart(fig)

    st.subheader("Best Group by Scenario")

    winners = scenario_data.loc[
        scenario_data.groupby(
            "scenario"
        )[metric].idxmax()
    ]

    st.dataframe(
        winners.round(3),
        use_container_width=True,
        hide_index=True
    )

    st.caption(
        "These are descriptive winners based on "
        "selected average results, not significance tests."
    )

    st.subheader("Scenario Descriptions")

    st.markdown("""
    - **Normal:** Standard training environment.
    - **High Speed:** Objects fall 50% faster.
    - **Trash Rain:** Higher initial trash probability.
    - **Narrow Basket:** Reduced basket width.
    - **Slow Player:** Reduced movement speed.
    - **Chaos:** Changing spawn intervals and object speeds.
    """)


# ==========================================
# LEARNING CURVES
# ==========================================

elif page == "Learning Curves":

    st.subheader("Training Progress")

    st.caption(
        "Learning curves are reconstructed from "
        "Stable-Baselines3 Monitor logs."
    )

    training_frames = []

    for folder in RESULTS.glob("DQN_*"):

        match = re.fullmatch(
            r"DQN_([ABCDE])_seed(\d+)_2000000",
            folder.name
        )

        if not match:
            continue

        group = match.group(1)
        seed = int(match.group(2))

        if group not in selected_groups:
            continue

        if seed not in selected_seeds:
            continue

        path = folder / "training.monitor.csv"

        if not path.exists():
            continue

        df = load_csv(path) if False else pd.read_csv(
            path,
            comment="#"
        )

        df["group"] = group
        df["training_seed"] = seed

        df["timesteps"] = df["l"].cumsum()

        training_frames.append(df)

    if not training_frames:

        st.warning(
            "Training Monitor logs could not be found."
        )

    else:

        metric_options = {
            "score": "Game Score",
            "survival_seconds": "Survival Time",
            "fruit_catch_rate": "Fruit Catch Rate",
            "trash_avoid_rate": "Trash Avoidance",
            "r": "Training Reward",
            "l": "Episode Length"
        }

        available = [
            key for key in metric_options
            if all(
                key in df.columns
                for df in training_frames
            )
        ]

        metric = st.selectbox(
            "Training Metric",
            options=available,
            format_func=lambda x: metric_options[x]
        )

        window = st.slider(
            "Moving Average Window (Episodes)",
            min_value=10,
            max_value=200,
            value=50,
            step=10
        )

        fig = go.Figure()

        for df in training_frames:

            group = df["group"].iloc[0]
            seed = df["training_seed"].iloc[0]

            smoothed = df[metric].rolling(
                window,
                min_periods=1
            ).mean()

            fig.add_trace(
                go.Scatter(
                    x=df["timesteps"],
                    y=smoothed,
                    mode="lines",
                    name=f"{group} | Seed {seed}",
                    line=dict(
                        color=COLORS[group],
                        width=2,
                        dash={
                            42: "solid",
                            123: "dash",
                            456: "dot"
                        }.get(seed, "solid")
                    )
                )
            )

        fig.update_layout(
            title="Training Learning Curves",
            xaxis_title="Training Timesteps",
            yaxis_title=metric_options[metric]
        )

        show_chart(fig)

        if metric == "r":

            st.warning(
                "Raw training rewards are not directly "
                "comparable across different penalty groups."
            )

        st.info(
            "These curves represent training episodes. "
            "Scenario filters do not apply to training logs. "
            "Training took place in the normal environment."
        )


# ==========================================
# STATISTICAL ANALYSIS
# ==========================================

elif page == "Statistical Analysis":

    st.subheader("Independent Training Statistics")

    metric = st.selectbox(
        "Statistical Metric",
        options=list(METRICS.keys()),
        format_func=lambda x: METRICS[x]
    )

    data = convert_metric(
        model_means,
        metric
    )

    stats = data.groupby(
        "group"
    )[metric].agg(
        ["mean", "std", "count"]
    ).reset_index()

    # Two-sided 95% Student t critical values.
    # The experiment contains at most three seeds.

    t_values = {
        2: 12.7062,
        3: 4.3027
    }

    stats["ci95"] = stats.apply(
        lambda row:
            t_values.get(row["count"], np.nan)
            * row["std"]
            / np.sqrt(row["count"]),
        axis=1
    )

    stats["lower_ci"] = (
        stats["mean"] - stats["ci95"]
    )

    stats["upper_ci"] = (
        stats["mean"] + stats["ci95"]
    )

    fig = px.bar(
        stats,
        x="group",
        y="mean",
        color="group",
        color_discrete_map=COLORS,
        error_y="ci95",
        title="Mean and 95% Confidence Interval"
    )

    show_chart(fig)

    st.dataframe(
        stats.round(4),
        use_container_width=True,
        hide_index=True
    )

    fig = px.bar(
        stats,
        x="group",
        y="std",
        color="group",
        color_discrete_map=COLORS,
        title="Variation Between Independent Models"
    )

    show_chart(fig)

    st.warning(
        "Only three independent training seeds are "
        "available per group. Confidence intervals "
        "are exploratory and may be wide. "
        "A single seed cannot provide an interval."
    )

    st.subheader("Raw Evaluation Data")

    st.dataframe(
        filtered,
        use_container_width=True,
        hide_index=True
    )

    st.download_button(
        label="Download Filtered Results",
        data=filtered.to_csv(index=False),
        file_name="fruitai_filtered_results.csv",
        mime="text/csv"
    )


st.divider()

st.caption(
    "FruitAI Research Lab | "
    "Deep Q-Network | Experimental Reward Design"
)
