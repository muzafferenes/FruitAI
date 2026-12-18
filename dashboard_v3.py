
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
        legend_title_text=fig.layout.legend.title.text or "Reward Group",
        font=dict(size=13)
    )

    return fig


def show_chart(fig):
    st.plotly_chart(
        style_chart(fig),
        use_container_width=True
    )



# World Model research pages (independent of DQN filters)
import json

WM_PAGES = ["WM Architecture", "WM Dataset", "WM Training", "WM Predictions", "MPC Comparison"]

def read_json(path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None

def tr(en, tur):
    return tur if st.session_state.get("language") == "Türkçe" else en

def wm_chart(fig):
    fig.update_layout(height=340, legend_title_text=tr("Series", "Seri"))
    show_chart(fig)

def wm_page(page):
    st.title(tr("FruitAI | World Model Research", "FruitAI | Dünya Modeli Araştırması"))
    st.caption(tr("Learned dynamics • Probabilistic events • Predictive planning", "Öğrenilmiş dinamikler • Olasılıksal olaylar • Öngörülü planlama"))
    if st.button(tr("Refresh results", "Sonuçları yenile")):
        st.rerun()
    if page == "WM Architecture":
        st.subheader(tr("Object-centric learned dynamics", "Nesne merkezli öğrenilmiş dinamikler"))
        st.graphviz_chart('''digraph {
        graph [rankdir=LR bgcolor="transparent" pad=0.25 nodesep=0.4 ranksep=0.65];
        node [shape=box style="rounded,filled" fontname="Arial" fontsize=14 margin=0.2 color="#64748b" fontcolor="white" fillcolor="#243449"];
        edge [color="#94a3b8" arrowsize=0.7];
        Obs [label="Observation\\n101 features" fillcolor="#334155"];
        Player [label="Player MLP\\nPosition" fillcolor="#1d4ed8"];
        Objects [label="Shared object MLP\\nMotion" fillcolor="#1d4ed8"];
        Spawn [label="Spawn network\\nDistributions" fillcolor="#6d28d9"];
        Events [label="Event network\\nCollision probabilities" fillcolor="#9a3412"];
        Rollout [label="Future rollout\\n16 decisions" fillcolor="#047857"];
        MPC [label="CEM-MPC\\nPending integration" style="rounded,filled,dashed"];
        Action [label="Candidate actions"];
        Obs -> {Player Objects Spawn}; Action -> Player; Action -> Events;
        {Player Objects} -> Events; {Player Objects Events Spawn} -> Rollout; Rollout -> MPC;
        }''', use_container_width=True)
        st.dataframe(pd.DataFrame([
            [tr("Player", "Oyuncu"), "5 → 64 → 64 → 1", tr("Horizontal displacement", "Yatay yer değiştirme")],
            [tr("Objects", "Nesneler"), "5 → 128 × 3 → 3", tr("Position and speed changes", "Konum ve hız değişimi")],
            [tr("Events", "Olaylar"), "14 → 128 × 3 → 3", tr("Alive / caught / exited", "Aktif / yakalandı / çıktı")],
            [tr("Spawn", "Üretim"), tr("Probabilistic heads", "Olasılıksal çıkışlar"), tr("Timing, type, position, speed", "Zaman, tür, konum, hız")]
        ], columns=[tr("Module", "Modül"), tr("Architecture", "Mimari"), tr("Output", "Çıktı")]), hide_index=True, use_container_width=True)
        st.info(tr("SiLU activations. MPC performance is not yet measured.", "SiLU aktivasyonları. MPC performansı henüz ölçülmedi."))
        return
    if page == "WM Dataset":
        paths = sorted((ROOT / "worldmodel" / "data").glob("*/manifest.json"))
        if not paths:
            st.info(tr("No dataset manifests found.", "Veri manifesti bulunamadı.")); return
        path = st.selectbox(tr("Dataset", "Veri seti"), paths, format_func=lambda p:p.parent.name, index=next((i for i,p in enumerate(paths) if p.parent.name=="full1m"),0))
        m = read_json(path)
        if not m:
            st.warning(tr("Manifest unavailable.", "Manifest okunamadı.")); return
        splits = m.get("splits", {})
        c = st.columns(3)
        c[0].metric(tr("Recorded steps", "Kayıtlı adım"), f"{sum(v.get('steps',0) for v in splits.values()):,}")
        c[1].metric(tr("Episodes", "Oyun"), f"{sum(v.get('episodes',0) for v in splits.values()):,}")
        c[2].metric(tr("Collection", "Veri toplama"), tr("Complete", "Tamamlandı") if m.get("completed") else tr("Incomplete", "Eksik"))
        if not splits: return
        split = st.selectbox(tr("Split", "Veri bölümü"), list(splits))
        d = splits[split]
        left,right=st.columns(2)
        levels=d.get("steps_per_level", [])
        with left:
            if levels: wm_chart(px.bar(x=list(range(1,len(levels)+1)),y=levels,labels={"x":tr("Level","Seviye"),"y":tr("Steps","Adım")},title=tr("Level coverage","Seviye dağılımı")))
        with right:
            values=d.get("steps_per_policy",{})
            if values: wm_chart(px.pie(names=list(values),values=list(values.values()),hole=.55,title=tr("Behaviour mix","Davranış dağılımı")))
        left,right=st.columns(2)
        for panel,key,title in [(left,"outcomes",tr("Observed events","Gözlenen olaylar")),(right,"spawns_per_kind",tr("Spawned objects","Üretilen nesneler"))]:
            with panel:
                values=d.get(key,{})
                if values:
                    colors=["#22c55e" if k in ("fruit_caught","apple","orange","banana","grape") else "#f59e0b" if k=="trash_avoided" else "#94a3b8" if k=="fruit_missed" else "#ef4444" for k in values]
                    fig=go.Figure(go.Bar(x=list(values),y=list(values.values()),marker_color=colors,text=list(values.values()),textposition="auto"))
                    fig.update_layout(title=title); wm_chart(fig)
        with st.expander(tr("Raw data", "Ham veri")): st.json(d)
        return
    if page == "MPC Comparison":
        st.info(tr("Awaiting Stage 3 evaluation. No MPC results imported.", "Üçüncü aşama bekleniyor. MPC sonuçları henüz aktarılmadı."))
        return

    runs = sorted(p.parent for p in (RESULTS / "wm_mpc").glob("*/config.json"))
    if not runs:
        st.info("No World Model training runs found."); return
    run = st.selectbox("Training run", runs, format_func=lambda p:p.name, index=len(runs)-1)
    config = read_json(run / "config.json") or {}
    history=[]
    path=run / "val_metrics.jsonl"
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            try: history.append(json.loads(line))
            except ValueError: continue
    if page == "WM Training":
        path=run / "train_log.csv"
        if path.exists():
            try: df=pd.read_csv(path).dropna(subset=["iteration"])
            except (ValueError, OSError): df=pd.DataFrame()
            if not df.empty:
                c=st.columns(3)
                c[0].metric("Logged iteration", int(df.iteration.max()))
                c[1].metric("Elapsed (min)", f"{df.seconds.max()/60:.1f}")
                c[2].metric("Latest horizon", int(df.horizon.iloc[-1]))
                cols=[x for x in ["player","motion","event","multi","spawn","lr"] if x in df]
                metric=st.selectbox("Training metric",cols)
                fig=px.line(df,x="iteration",y=metric,color=df.horizon.astype(str),title=tr("Training log by horizon","Ufka göre eğitim kaybı"),log_y=st.checkbox(tr("Log scale","Logaritmik ölçek")))
                fig.update_layout(legend_title_text=tr("Prediction horizon","Tahmin ufku")); show_chart(fig)
                st.caption("Losses across curriculum horizons need not be directly comparable.")
        if history:
            scores=pd.DataFrame([{"iteration":r["iteration"],**r["scores"]} for r in history])
            for col in ["dynamics","spawn"]:
                if col in scores: show_chart(px.line(scores,x="iteration",y=col,markers=True,title=f"Validation score: {col}"))
        with st.expander("Run configuration"): st.json(config)
        return
    report=read_json(run / "eval_val.json")
    if report:
        st.caption("Validation report from saved checkpoint")
    elif history:
        report=history[-1]; st.caption("Latest logged validation iteration (not necessarily best checkpoint)")
    else:
        st.info("Awaiting first validation report."); return
    rows=[]; events=[]
    for k,d in report.get("dynamics",{}).items():
        rows.append({"horizon":int(k),**{a:b for a,b in d.items() if isinstance(b,(int,float))}})
        for event in ["trash_caught","fruit_caught","exited"]:
            if event in d: events.append({"horizon":int(k),"event":event,**{a:b for a,b in d[event].items() if isinstance(b,(int,float))}})
    if rows:
        df=pd.DataFrame(rows).sort_values("horizon")
        cols=[x for x in ["object_y_mae","object_y_mae_constant_velocity","player_x_mae","player_x_mae_stays"] if x in df]
        if cols:
            df["seconds"]=df.horizon/15
            last=df.iloc[-1]; c=st.columns(3)
            c[0].metric(tr("Object MAE (px)","Nesne hatası (px)"),f"{last.object_y_mae:.3f}")
            c[1].metric(tr("Player MAE (px)","Oyuncu hatası (px)"),f"{last.player_x_mae:.3f}")
            c[2].metric(tr("Horizon (s)","Tahmin ufku (sn)"),f"{last.seconds:.3f}")
            left,right=st.columns(2)
            with left: wm_chart(px.line(df,x="seconds",y=["object_y_mae","player_x_mae"],markers=True,title=tr("Learned model errors (px)","Öğrenilmiş model hataları (px)")))
            with right: wm_chart(px.line(df,x="seconds",y=cols,markers=True,log_y=True,title=tr("Reference comparison (log scale)","Referans karşılaştırması (log ölçek)")))
        st.dataframe(df,hide_index=True)
    if events:
        df=pd.DataFrame(events).sort_values("horizon")
        cols=[x for x in ["pr_auc","f1","precision","recall","ece"] if x in df]
        metric=st.selectbox("Event metric",cols)
        show_chart(px.line(df,x="horizon",y=metric,color="event",markers=True,title="Event prediction"))
        st.dataframe(df,hide_index=True)
    st.caption("Validation on recorded action sequences is not evidence of successful MPC gameplay. AP is not accuracy.")
    with st.expander("Spawn prediction metrics"): st.json(report.get("spawn",{}))
    with st.expander("Spawn count rollout"): st.json(report.get("spawn_count_rollout",{}))

st.sidebar.title("🍎 FruitAI")
st.sidebar.radio("Language / Dil", ["English", "Türkçe"], key="language")
section = st.sidebar.radio(tr("Research section","Araştırma bölümü"), ["Overview", "DQN experiments", "World Model + MPC"], format_func=lambda x: {"Overview":tr("Overview","Genel bakış"),"DQN experiments":tr("DQN experiments","DQN deneyleri")}.get(x,x))
if section == "Overview":
    st.title("FruitAI Research Lab")
    st.caption(tr("Two research stages • One game environment", "İki araştırma aşaması • Tek oyun ortamı"))
    left,right=st.columns(2)
    with left:
        st.header("01 | DQN")
        st.write(tr("Reward and penalty experiments", "Ödül ve ceza deneyleri"))
        path=EXPERIMENT / "all_results.csv"
        if path.exists():
            data=load_csv(path)
            st.metric(tr("Evaluation games","Test oyunu"),f"{len(data):,}")
            if "group" in data: st.metric(tr("Reward groups","Ödül grubu"),data.group.nunique())
    with right:
        st.header("02 | World Model + MPC")
        st.write(tr("Learn future dynamics and plan actions", "Gelecek dinamiklerini öğren ve hareketleri planla"))
        m=read_json(ROOT / "worldmodel/data/full1m/manifest.json") or {}
        if m: st.metric(tr("Recorded steps","Kayıtlı adım"),f"{sum(v.get('steps',0) for v in m.get('splits',{}).values()):,}")
        r=read_json(RESULTS / "wm_mpc/wm_full1m/eval_val.json") or {}
        if r:
            st.metric(tr("Validation trash F1 (16 steps)","Doğrulama çöp F1 (16 adım)"),f"{r['dynamics']['16']['trash_caught']['f1']:.2%}")
        st.info(tr("MPC gameplay evaluation pending.","MPC oyun değerlendirmesi bekleniyor."))
    st.stop()
if section == "World Model + MPC":
    wm_page(st.sidebar.radio(tr("Navigation","Sayfalar"), WM_PAGES, format_func=lambda x: dict(zip(WM_PAGES,["WM Mimari","WM Veri seti","WM Eğitim","WM Tahminler","MPC Karşılaştırma"])).get(x,x) if st.session_state.language=="Türkçe" else x))
    st.stop()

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
