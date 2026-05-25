import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import joblib
import warnings
warnings.filterwarnings("ignore")

# ─── Page Config ────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="GymIQ · Analytics Dashboard",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ─── Load Data ───────────────────────────────────────────────────────────────
@st.cache_data
def load_data():
    df = pd.read_csv("gym_members_exercise_tracking.csv")
    return df

@st.cache_resource
def load_model():
    return joblib.load("linear_model.pkl")

df = load_data()
model = load_model()

# ─── Custom CSS ───────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Bebas+Neue&family=DM+Sans:wght@300;400;500;600&family=JetBrains+Mono:wght@400;600&display=swap');

/* ── Root Variables ── */
:root {
    --bg:        #0a0c0f;
    --surface:   #12161c;
    --surface2:  #1a2030;
    --border:    #252d3a;
    --accent:    #00e5a0;
    --accent2:   #ff5c5c;
    --accent3:   #5c8dff;
    --text:      #e8edf5;
    --muted:     #6b7a94;
    --font-head: 'Bebas Neue', sans-serif;
    --font-body: 'DM Sans', sans-serif;
    --font-mono: 'JetBrains Mono', monospace;
}

/* ── Global ── */
html, body, [class*="css"] {
    font-family: var(--font-body) !important;
    background-color: var(--bg) !important;
    color: var(--text) !important;
}

/* ── Sidebar ── */
section[data-testid="stSidebar"] {
    background: var(--surface) !important;
    border-right: 1px solid var(--border) !important;
    padding-top: 0 !important;
}
section[data-testid="stSidebar"] > div {
    padding-top: 1.5rem !important;
}

/* ── Main area ── */
.main .block-container {
    padding: 1.5rem 2.5rem 3rem !important;
    max-width: 1400px !important;
}

/* ── Headings ── */
h1, h2, h3 { font-family: var(--font-head) !important; letter-spacing: 0.04em !important; }

/* ── Metric cards ── */
[data-testid="metric-container"] {
    background: var(--surface) !important;
    border: 1px solid var(--border) !important;
    border-radius: 12px !important;
    padding: 1.2rem 1.4rem !important;
    position: relative;
    overflow: hidden;
}
[data-testid="metric-container"]::before {
    content: '';
    position: absolute; top: 0; left: 0; right: 0;
    height: 3px;
    background: linear-gradient(90deg, var(--accent), var(--accent3));
}
[data-testid="stMetricValue"] {
    font-family: var(--font-head) !important;
    font-size: 2rem !important;
    color: var(--accent) !important;
}
[data-testid="stMetricLabel"] {
    color: var(--muted) !important;
    font-size: 0.75rem !important;
    letter-spacing: 0.08em !important;
    text-transform: uppercase !important;
}
[data-testid="stMetricDelta"] {
    font-family: var(--font-mono) !important;
    font-size: 0.75rem !important;
}

/* ── Tabs ── */
.stTabs [data-baseweb="tab-list"] {
    background: var(--surface) !important;
    border-radius: 10px !important;
    border: 1px solid var(--border) !important;
    padding: 4px !important;
    gap: 4px !important;
}
.stTabs [data-baseweb="tab"] {
    background: transparent !important;
    border: none !important;
    color: var(--muted) !important;
    font-family: var(--font-body) !important;
    font-weight: 500 !important;
    border-radius: 8px !important;
    padding: 0.5rem 1.2rem !important;
    transition: all 0.2s !important;
}
.stTabs [aria-selected="true"] {
    background: var(--accent) !important;
    color: #000 !important;
    font-weight: 600 !important;
}

/* ── Buttons ── */
.stButton > button {
    background: var(--accent) !important;
    color: #000 !important;
    border: none !important;
    border-radius: 8px !important;
    font-family: var(--font-body) !important;
    font-weight: 600 !important;
    padding: 0.6rem 2rem !important;
    transition: all 0.2s !important;
    width: 100% !important;
}
.stButton > button:hover {
    transform: translateY(-1px) !important;
    box-shadow: 0 4px 20px rgba(0,229,160,0.35) !important;
}

/* ── Selectbox / Slider labels ── */
.stSelectbox label, .stSlider label, .stNumberInput label {
    color: var(--muted) !important;
    font-size: 0.78rem !important;
    letter-spacing: 0.06em !important;
    text-transform: uppercase !important;
    font-weight: 500 !important;
}

/* ── Inputs ── */
.stSelectbox [data-baseweb="select"] > div,
.stNumberInput input {
    background: var(--surface2) !important;
    border-color: var(--border) !important;
    color: var(--text) !important;
    border-radius: 8px !important;
}

/* ── Slider ── */
.stSlider [data-baseweb="slider"] {
    accent-color: var(--accent) !important;
}

/* ── Plotly chart backgrounds ── */
.js-plotly-plot { border-radius: 12px; overflow: hidden; }

/* ── Section headers ── */
.section-header {
    font-family: var(--font-head);
    font-size: 1.6rem;
    letter-spacing: 0.05em;
    color: var(--text);
    margin-bottom: 0.1rem;
    line-height: 1;
}
.section-sub {
    font-size: 0.8rem;
    color: var(--muted);
    margin-bottom: 1.2rem;
    letter-spacing: 0.04em;
}

/* ── Prediction result box ── */
.pred-box {
    background: linear-gradient(135deg, #0d2a1f 0%, #0d1f2a 100%);
    border: 1px solid var(--accent);
    border-radius: 16px;
    padding: 2rem;
    text-align: center;
    margin-top: 1rem;
}
.pred-number {
    font-family: var(--font-head);
    font-size: 4rem;
    color: var(--accent);
    line-height: 1;
}
.pred-label {
    font-size: 0.85rem;
    color: var(--muted);
    letter-spacing: 0.1em;
    text-transform: uppercase;
    margin-top: 0.4rem;
}

/* ── Sidebar logo ── */
.sidebar-logo {
    font-family: 'Bebas Neue', sans-serif;
    font-size: 2.4rem;
    letter-spacing: 0.08em;
    background: linear-gradient(90deg, #00e5a0, #5c8dff);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    text-align: center;
    padding: 0.5rem 0 1.2rem;
    border-bottom: 1px solid #252d3a;
    margin-bottom: 1.5rem;
}
.sidebar-tagline {
    font-size: 0.68rem;
    color: #6b7a94;
    text-align: center;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    margin-top: -1.2rem;
    margin-bottom: 1rem;
}

/* ── Stat pill ── */
.stat-pill {
    display: inline-block;
    background: var(--surface2);
    border: 1px solid var(--border);
    border-radius: 100px;
    padding: 0.3rem 1rem;
    font-size: 0.75rem;
    color: var(--muted);
    margin-right: 0.5rem;
    margin-bottom: 0.5rem;
    font-family: var(--font-mono);
}

/* ── Dataframe ── */
[data-testid="stDataFrame"] {
    border-radius: 12px !important;
    overflow: hidden !important;
}

/* ── Scrollbar ── */
::-webkit-scrollbar { width: 6px; height: 6px; }
::-webkit-scrollbar-track { background: var(--bg); }
::-webkit-scrollbar-thumb { background: var(--border); border-radius: 3px; }
::-webkit-scrollbar-thumb:hover { background: var(--muted); }

/* ── Divider ── */
hr { border-color: var(--border) !important; margin: 1.5rem 0 !important; }

/* ── Radio ── */
.stRadio [data-testid="stMarkdownContainer"] p {
    font-size: 0.82rem !important;
    color: var(--muted) !important;
}
</style>
""", unsafe_allow_html=True)

COLORS = {
    "bg":       "#0a0c0f",
    "surface":  "#12161c",
    "surface2": "#1a2030",
    "border":   "#252d3a",
    "accent":   "#00e5a0",
    "accent2":  "#ff5c5c",
    "accent3":  "#5c8dff",
    "text":     "#e8edf5",
    "muted":    "#6b7a94",
}
PALETTE = ["#00e5a0", "#5c8dff", "#ff5c5c", "#ffc55c", "#c45cff", "#5cf4ff"]
WORKOUT_COLORS = {"Yoga": "#c45cff", "HIIT": "#ff5c5c", "Cardio": "#5c8dff", "Strength": "#00e5a0"}

def style_fig(fig, height=380, legend=True):
    fig.update_layout(
        height=height,
        paper_bgcolor=COLORS["surface"],
        plot_bgcolor=COLORS["bg"],
        font_family="DM Sans",
        font_color=COLORS["text"],
        title_font_size=14,
        title_font_color=COLORS["text"],
        legend=dict(
            bgcolor=COLORS["surface"],
            bordercolor=COLORS["border"],
            font_color=COLORS["muted"],
            font_size=11,
        ) if legend else dict(visible=False),
        margin=dict(l=16, r=16, t=40, b=16),
        xaxis=dict(
            gridcolor=COLORS["border"],
            linecolor=COLORS["border"],
            tickfont=dict(color=COLORS["muted"], size=10),
            title_font_color=COLORS["muted"],
        ),
        yaxis=dict(
            gridcolor=COLORS["border"],
            linecolor=COLORS["border"],
            tickfont=dict(color=COLORS["muted"], size=10),
            title_font_color=COLORS["muted"],
        ),
    )
    return fig

# ─── Sidebar ─────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown('<div class="sidebar-logo">GymIQ</div>', unsafe_allow_html=True)
    st.markdown('<div class="sidebar-tagline">Exercise Intelligence Platform</div>', unsafe_allow_html=True)

    st.markdown("### 🔍 Filters")
    gender_filter = st.multiselect("Gender", options=df["Gender"].unique(), default=list(df["Gender"].unique()))
    workout_filter = st.multiselect("Workout Type", options=df["Workout_Type"].unique(), default=list(df["Workout_Type"].unique()))
    age_range = st.slider("Age Range", int(df.Age.min()), int(df.Age.max()), (18, 60))
    exp_map = {1: "Beginner", 2: "Intermediate", 3: "Advanced"}
    exp_levels = st.multiselect("Experience Level", options=[1, 2, 3], default=[1, 2, 3],
                                format_func=lambda x: exp_map[x])

    st.markdown("---")
    st.markdown(f"""
    <div style='font-size:0.7rem; color:{COLORS["muted"]}; line-height:1.8;'>
        <b style='color:{COLORS["accent"]}'>973</b> members &nbsp;·&nbsp;
        <b style='color:{COLORS["accent"]}'>15</b> features<br>
        Linear Regression model loaded ✓
    </div>""", unsafe_allow_html=True)

# Apply filters
filtered = df[
    df["Gender"].isin(gender_filter) &
    df["Workout_Type"].isin(workout_filter) &
    df["Age"].between(*age_range) &
    df["Experience_Level"].isin(exp_levels)
]

# ─── Top header ──────────────────────────────────────────────────────────────
st.markdown("""
<div style='display:flex; align-items:baseline; gap:1rem; margin-bottom:0.5rem;'>
    <span style='font-family:Bebas Neue; font-size:3rem; letter-spacing:0.06em; line-height:1;
                 background:linear-gradient(90deg,#00e5a0,#5c8dff); -webkit-background-clip:text;
                 -webkit-text-fill-color:transparent;'>GymIQ Analytics</span>
    <span style='font-size:0.75rem; color:#6b7a94; letter-spacing:0.12em; text-transform:uppercase;
                 padding:0.2rem 0.8rem; border:1px solid #252d3a; border-radius:100px;'>Dashboard</span>
</div>
<p style='color:#6b7a94; font-size:0.85rem; margin-bottom:1.5rem; letter-spacing:0.02em;'>
    Real-time insights from gym member exercise tracking data
</p>
""", unsafe_allow_html=True)

# ─── KPI Row ─────────────────────────────────────────────────────────────────
k1, k2, k3, k4, k5 = st.columns(5)
with k1:
    st.metric("Total Members", f"{len(filtered):,}", delta=f"{len(filtered)-len(df):+,}" if len(filtered)!=len(df) else None)
with k2:
    st.metric("Avg Calories Burned", f"{filtered['Calories_Burned'].mean():,.0f}", "kcal/session")
with k3:
    st.metric("Avg Session Duration", f"{filtered['Session_Duration (hours)'].mean():.2f}", "hours")
with k4:
    st.metric("Avg BMI", f"{filtered['BMI'].mean():.1f}", "")
with k5:
    st.metric("Avg Fat %", f"{filtered['Fat_Percentage'].mean():.1f}%", "")

st.markdown("<br>", unsafe_allow_html=True)

# ─── Tabs ─────────────────────────────────────────────────────────────────────
tab1, tab2, tab3, tab4 = st.tabs(["📊  Overview", "🏋️  Workout Analysis", "🫀  Health Metrics", "⚡  Calorie Predictor"])

# ════════════════════════ TAB 1: OVERVIEW ═════════════════════════════════════
with tab1:
    c1, c2 = st.columns([1.1, 1])

    with c1:
        st.markdown('<div class="section-header">Workout Distribution</div>', unsafe_allow_html=True)
        st.markdown('<div class="section-sub">Session count by type</div>', unsafe_allow_html=True)
        wt_counts = filtered["Workout_Type"].value_counts()
        fig = go.Figure(go.Pie(
            labels=wt_counts.index,
            values=wt_counts.values,
            hole=0.62,
            marker_colors=[WORKOUT_COLORS.get(w, "#888") for w in wt_counts.index],
            textinfo="label+percent",
            textfont=dict(size=11, color="#e8edf5"),
            hovertemplate="<b>%{label}</b><br>Members: %{value}<br>Share: %{percent}<extra></extra>",
        ))
        fig.add_annotation(text=f"<b>{len(filtered)}</b>", x=0.5, y=0.55, font_size=26,
                           font_color=COLORS["accent"], showarrow=False)
        fig.add_annotation(text="members", x=0.5, y=0.42, font_size=11,
                           font_color=COLORS["muted"], showarrow=False)
        fig = style_fig(fig, legend=True)
        st.plotly_chart(fig, width="stretch")

    with c2:
        st.markdown('<div class="section-header">Age Distribution</div>', unsafe_allow_html=True)
        st.markdown('<div class="section-sub">Members by age group</div>', unsafe_allow_html=True)
        fig = px.histogram(
            filtered, x="Age", nbins=20,
            color_discrete_sequence=[COLORS["accent3"]],
        )
        fig.update_traces(marker_line_color=COLORS["bg"], marker_line_width=1.5, opacity=0.85)
        fig = style_fig(fig)
        fig.update_layout(bargap=0.08, showlegend=False)
        st.plotly_chart(fig, width="stretch")

    st.markdown("---")
    c3, c4 = st.columns(2)

    with c3:
        st.markdown('<div class="section-header">Experience Level Breakdown</div>', unsafe_allow_html=True)
        st.markdown('<div class="section-sub">Beginner · Intermediate · Advanced</div>', unsafe_allow_html=True)
        exp_counts = filtered["Experience_Level"].map(exp_map).value_counts()
        fig = go.Figure(go.Bar(
            x=exp_counts.values, y=exp_counts.index,
            orientation="h",
            marker_color=[COLORS["accent"], COLORS["accent3"], COLORS["accent2"]],
            text=exp_counts.values, textposition="auto",
            textfont=dict(color="#000", weight=700, size=12),
            hovertemplate="<b>%{y}</b>: %{x} members<extra></extra>",
        ))
        fig = style_fig(fig, height=280)
        st.plotly_chart(fig, width="stretch")

    with c4:
        st.markdown('<div class="section-header">Gender Split by Workout</div>', unsafe_allow_html=True)
        st.markdown('<div class="section-sub">Male vs Female across workout types</div>', unsafe_allow_html=True)
        gw = filtered.groupby(["Workout_Type", "Gender"]).size().reset_index(name="count")
        fig = px.bar(gw, x="Workout_Type", y="count", color="Gender",
                     barmode="group",
                     color_discrete_map={"Male": COLORS["accent3"], "Female": COLORS["accent2"]})
        fig.update_traces(marker_line_width=0, opacity=0.9)
        fig = style_fig(fig, height=280)
        st.plotly_chart(fig, width="stretch")

# ════════════════════════ TAB 2: WORKOUT ANALYSIS ═════════════════════════════
with tab2:
    st.markdown('<div class="section-header">Calories Burned by Workout Type</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-sub">Distribution across all session types</div>', unsafe_allow_html=True)

    fig = go.Figure()
    for wt in filtered["Workout_Type"].unique():
        sub = filtered[filtered["Workout_Type"] == wt]["Calories_Burned"]
        fig.add_trace(go.Violin(
            y=sub, name=wt,
            fillcolor=WORKOUT_COLORS.get(wt, "#888"),
            line_color=WORKOUT_COLORS.get(wt, "#888"),
            opacity=0.75, box_visible=True, meanline_visible=True,
            points="outliers",
            hovertemplate=f"<b>{wt}</b><br>Calories: %{{y:.0f}}<extra></extra>",
        ))
    fig = style_fig(fig, height=380)
    fig.update_layout(violingap=0.2, violinmode="overlay" if len(workout_filter) > 3 else "group")
    st.plotly_chart(fig, width="stretch")

    c1, c2 = st.columns(2)
    with c1:
        st.markdown('<div class="section-header">Session Duration vs Calories</div>', unsafe_allow_html=True)
        st.markdown('<div class="section-sub">Colored by workout type</div>', unsafe_allow_html=True)
        fig = px.scatter(
            filtered, x="Session_Duration (hours)", y="Calories_Burned",
            color="Workout_Type", color_discrete_map=WORKOUT_COLORS,
            size="Weight (kg)", size_max=14, opacity=0.7,
            hover_data=["Age", "Gender", "BMI"],
        )
        fig.update_traces(marker_line_width=0.5, marker_line_color=COLORS["bg"])
        fig = style_fig(fig, height=360)
        st.plotly_chart(fig, width="stretch")

    with c2:
        st.markdown('<div class="section-header">Workout Frequency vs Calories</div>', unsafe_allow_html=True)
        st.markdown('<div class="section-sub">Days per week impact</div>', unsafe_allow_html=True)
        wf_avg = filtered.groupby(["Workout_Frequency (days/week)", "Workout_Type"])["Calories_Burned"].mean().reset_index()
        fig = px.line(
            wf_avg, x="Workout_Frequency (days/week)", y="Calories_Burned",
            color="Workout_Type", color_discrete_map=WORKOUT_COLORS,
            markers=True, line_shape="spline",
        )
        fig.update_traces(line_width=2.5, marker_size=8)
        fig = style_fig(fig, height=360)
        st.plotly_chart(fig, width="stretch")

    st.markdown("---")
    st.markdown('<div class="section-header">Average Metrics by Workout Type</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-sub">Comparative summary table</div>', unsafe_allow_html=True)
    summary = filtered.groupby("Workout_Type").agg(
        Members=("Age", "count"),
        Avg_Calories=("Calories_Burned", "mean"),
        Avg_Duration=("Session_Duration (hours)", "mean"),
        Avg_BPM=("Avg_BPM", "mean"),
        Avg_Fat_Pct=("Fat_Percentage", "mean"),
        Avg_BMI=("BMI", "mean"),
    ).round(1).reset_index()
    summary.columns = ["Workout Type", "Members", "Avg Calories", "Avg Duration (h)", "Avg BPM", "Avg Fat %", "Avg BMI"]
    st.dataframe(
        summary.style
            .background_gradient(subset=["Avg Calories"], cmap="Greens")
            .background_gradient(subset=["Avg Fat %"], cmap="Reds")
            .format({"Avg Calories": "{:.0f}", "Avg Duration (h)": "{:.2f}", "Avg BPM": "{:.1f}"}),
        width="stretch", hide_index=True
    )

# ════════════════════════ TAB 3: HEALTH METRICS ═══════════════════════════════
with tab3:
    c1, c2 = st.columns(2)

    with c1:
        st.markdown('<div class="section-header">BMI vs Fat Percentage</div>', unsafe_allow_html=True)
        st.markdown('<div class="section-sub">Health composition landscape</div>', unsafe_allow_html=True)
        fig = px.scatter(
            filtered, x="BMI", y="Fat_Percentage",
            color="Gender", color_discrete_map={"Male": COLORS["accent3"], "Female": COLORS["accent2"]},
            trendline="ols", opacity=0.6,
            size="Calories_Burned", size_max=12,
            hover_data=["Age", "Workout_Type"],
        )
        fig.update_traces(marker_line_width=0)
        fig = style_fig(fig, height=380)
        st.plotly_chart(fig, width="stretch")

    with c2:
        st.markdown('<div class="section-header">Heart Rate Profile</div>', unsafe_allow_html=True)
        st.markdown('<div class="section-sub">Max · Avg · Resting BPM by experience level</div>', unsafe_allow_html=True)
        bpm_data = filtered.groupby("Experience_Level")[["Max_BPM", "Avg_BPM", "Resting_BPM"]].mean().reset_index()
        bpm_data["Experience_Level"] = bpm_data["Experience_Level"].map(exp_map)
        fig = go.Figure()
        for col, clr in zip(["Max_BPM", "Avg_BPM", "Resting_BPM"], [COLORS["accent2"], COLORS["accent3"], COLORS["accent"]]):
            fig.add_trace(go.Bar(name=col.replace("_", " "), x=bpm_data["Experience_Level"],
                                 y=bpm_data[col], marker_color=clr, opacity=0.85))
        fig.update_layout(barmode="group")
        fig = style_fig(fig, height=380)
        st.plotly_chart(fig, width="stretch")

    st.markdown("---")
    c3, c4 = st.columns([1, 1])

    with c3:
        st.markdown('<div class="section-header">Water Intake Distribution</div>', unsafe_allow_html=True)
        st.markdown('<div class="section-sub">Daily hydration patterns (liters)</div>', unsafe_allow_html=True)
        fig = px.histogram(
            filtered, x="Water_Intake (liters)", color="Gender",
            color_discrete_map={"Male": COLORS["accent3"], "Female": COLORS["accent2"]},
            barmode="overlay", nbins=20, opacity=0.75,
        )
        fig.update_traces(marker_line_width=0)
        fig = style_fig(fig, height=320)
        st.plotly_chart(fig, width="stretch")

    with c4:
        st.markdown('<div class="section-header">Correlation Heatmap</div>', unsafe_allow_html=True)
        st.markdown('<div class="section-sub">Numeric feature relationships</div>', unsafe_allow_html=True)
        num_cols = ["Age", "Weight (kg)", "BMI", "Fat_Percentage", "Calories_Burned",
                    "Session_Duration (hours)", "Avg_BPM", "Water_Intake (liters)"]
        corr = filtered[num_cols].corr().round(2)
        short = ["Age", "Weight", "BMI", "Fat%", "Calories", "Duration", "BPM", "Water"]
        fig = go.Figure(go.Heatmap(
            z=corr.values, x=short, y=short,
            colorscale=[[0, "#ff5c5c"], [0.5, COLORS["surface"]], [1, "#00e5a0"]],
            zmid=0, text=corr.values.round(2),
            texttemplate="%{text}", textfont_size=9,
            hovertemplate="<b>%{x} × %{y}</b><br>r = %{z:.2f}<extra></extra>",
        ))
        fig = style_fig(fig, height=320, legend=False)
        fig.update_layout(margin=dict(l=60, r=16, t=16, b=60))
        st.plotly_chart(fig, width="stretch")

# ════════════════════════ TAB 4: CALORIE PREDICTOR ════════════════════════════
with tab4:
    st.markdown("""
    <div style='background:linear-gradient(135deg,#0d2a1f,#0d1f2a); border:1px solid #252d3a;
                border-radius:16px; padding:1.2rem 1.8rem; margin-bottom:1.5rem;'>
        <div style='font-family:Bebas Neue; font-size:1.4rem; letter-spacing:0.06em;
                    color:#00e5a0; margin-bottom:0.3rem;'>⚡ AI Calorie Predictor</div>
        <div style='font-size:0.82rem; color:#6b7a94; line-height:1.6;'>
            Enter your workout parameters below and our trained linear regression model
            will predict your estimated calorie burn for the session.
        </div>
    </div>
    """, unsafe_allow_html=True)

    c_left, c_right = st.columns([1.2, 1])

    with c_left:
        st.markdown("#### Personal Stats")
        p1, p2 = st.columns(2)
        with p1:
            age_in = st.slider("Age", 18, 60, 30)
            weight_in = st.slider("Weight (kg)", 40, 130, 70)
            height_in = st.slider("Height (m)", 1.4, 2.1, 1.70, step=0.01)
        with p2:
            gender_in = st.selectbox("Gender", ["Male", "Female"])
            fat_in = st.slider("Fat %", 5.0, 50.0, 25.0, step=0.5)
            water_in = st.slider("Water Intake (L)", 1.0, 4.0, 2.5, step=0.1)

        st.markdown("#### Session Parameters")
        s1, s2 = st.columns(2)
        with s1:
            max_bpm_in = st.slider("Max BPM", 120, 220, 175)
            avg_bpm_in = st.slider("Avg BPM", 90, 200, 150)
            resting_bpm_in = st.slider("Resting BPM", 40, 100, 60)
        with s2:
            duration_in = st.slider("Duration (h)", 0.25, 3.0, 1.0, step=0.05)
            freq_in = st.slider("Workout Freq (days/wk)", 1, 7, 4)
            exp_in = st.selectbox("Experience Level", [1, 2, 3], format_func=lambda x: exp_map[x])

        workout_in = st.selectbox("Workout Type", ["Cardio", "HIIT", "Strength", "Yoga"])

        bmi_calc = round(weight_in / (height_in ** 2), 2)
        st.markdown(f"""
        <div style='background:{COLORS["surface2"]}; border:1px solid {COLORS["border"]};
                    border-radius:10px; padding:0.8rem 1.2rem; margin-top:0.5rem;
                    font-family:JetBrains Mono; font-size:0.82rem; color:{COLORS["muted"]};'>
            Auto-calculated BMI: <span style='color:{COLORS["accent"]}; font-weight:600;'>{bmi_calc}</span>
        </div>
        """, unsafe_allow_html=True)

        predict_btn = st.button("⚡  Predict Calories Burned")

    with c_right:
        st.markdown("#### Prediction Result")

        if predict_btn:
            # Build feature vector matching model's expected 17 features
            gender_male = 1 if gender_in == "Male" else 0
            gender_female = 1 - gender_male
            wt_cardio = 1 if workout_in == "Cardio" else 0
            wt_hiit = 1 if workout_in == "HIIT" else 0
            wt_strength = 1 if workout_in == "Strength" else 0
            wt_yoga = 1 if workout_in == "Yoga" else 0

            # 17 features: Age, Weight, Height, Max_BPM, Avg_BPM, Resting_BPM,
            #              Duration, Fat%, Water, Freq, Exp, BMI,
            #              Gender_F, Gender_M, WT_Cardio, WT_HIIT, WT_Strength (drop Yoga)
            features = np.array([[
                age_in, weight_in, height_in,
                max_bpm_in, avg_bpm_in, resting_bpm_in,
                duration_in, fat_in, water_in,
                freq_in, exp_in, bmi_calc,
                gender_female, gender_male,
                wt_cardio, wt_hiit, wt_strength
            ]])

            try:
                pred = model.predict(features)[0]
                pred = max(0, pred)

                st.markdown(f"""
                <div class="pred-box">
                    <div class="pred-label">Estimated Calories Burned</div>
                    <div class="pred-number">{pred:,.0f}</div>
                    <div class="pred-label">kcal · this session</div>
                </div>
                """, unsafe_allow_html=True)

                # Gauge chart
                max_cal = df["Calories_Burned"].max()
                avg_cal = df["Calories_Burned"].mean()
                fig = go.Figure(go.Indicator(
                    mode="gauge+number+delta",
                    value=pred,
                    delta={"reference": avg_cal, "valueformat": ".0f",
                           "increasing": {"color": COLORS["accent"]},
                           "decreasing": {"color": COLORS["accent2"]}},
                    number={"suffix": " kcal", "font": {"size": 28, "color": COLORS["accent"],
                                                         "family": "Bebas Neue"}},
                    gauge={
                        "axis": {"range": [0, max_cal], "tickfont": {"color": COLORS["muted"]}},
                        "bar": {"color": COLORS["accent"]},
                        "bgcolor": COLORS["surface2"],
                        "borderwidth": 0,
                        "steps": [
                            {"range": [0, avg_cal*0.5], "color": "#1a2030"},
                            {"range": [avg_cal*0.5, avg_cal], "color": "#1e2d25"},
                            {"range": [avg_cal, max_cal], "color": "#1a2836"},
                        ],
                        "threshold": {
                            "line": {"color": COLORS["accent2"], "width": 3},
                            "thickness": 0.8, "value": avg_cal
                        },
                    },
                    title={"text": "vs Dataset Average", "font": {"color": COLORS["muted"], "size": 11}},
                ))
                fig.update_layout(
                    height=280, paper_bgcolor=COLORS["surface"],
                    font_family="DM Sans", font_color=COLORS["text"],
                    margin=dict(l=20, r=20, t=40, b=20),
                )
                st.plotly_chart(fig, width="stretch")

                # Context stats
                pct = (df["Calories_Burned"] < pred).mean() * 100
                st.markdown(f"""
                <div style='display:flex; gap:1rem; flex-wrap:wrap; margin-top:0.8rem;'>
                    <div class='stat-pill'>Top {100-pct:.0f}% of members</div>
                    <div class='stat-pill'>Dataset avg: {avg_cal:.0f} kcal</div>
                    <div class='stat-pill'>Your excess: {pred-avg_cal:+.0f} kcal</div>
                </div>
                """, unsafe_allow_html=True)

            except Exception as e:
                st.error(f"Prediction error: {e}. Please check the model's expected features.")

        else:
            st.markdown(f"""
            <div style='background:{COLORS["surface2"]}; border:2px dashed {COLORS["border"]};
                        border-radius:16px; padding:3rem; text-align:center; margin-top:1rem;'>
                <div style='font-size:3rem; margin-bottom:1rem;'>⚡</div>
                <div style='font-family:Bebas Neue; font-size:1.4rem; color:{COLORS["muted"]};
                            letter-spacing:0.06em;'>Fill in your details</div>
                <div style='font-size:0.8rem; color:{COLORS["muted"]}; margin-top:0.4rem;'>
                    then click Predict to see your calorie burn estimate
                </div>
            </div>
            """, unsafe_allow_html=True)

            st.markdown(f"""
            <div style='margin-top:1.5rem;'>
                <div style='font-size:0.72rem; color:{COLORS["muted"]}; text-transform:uppercase;
                            letter-spacing:0.1em; margin-bottom:0.8rem;'>Model Info</div>
                <div style='font-size:0.8rem; color:{COLORS["text"]}; line-height:1.8;
                            font-family:JetBrains Mono;
                            background:{COLORS["surface"]}; padding:1rem; border-radius:8px;
                            border:1px solid {COLORS["border"]}'>
                    Type: Linear Regression<br>
                    Framework: scikit-learn<br>
                    Features: 17<br>
                    Intercept: {model.intercept_:.2f}<br>
                    Target: Calories_Burned
                </div>
            </div>
            """, unsafe_allow_html=True)

# ─── Footer ───────────────────────────────────────────────────────────────────
st.markdown(f"""
<div style='text-align:center; padding:2rem 0 0.5rem; color:{COLORS["muted"]};
            font-size:0.72rem; letter-spacing:0.08em;'>
    GYMIQ ANALYTICS DASHBOARD &nbsp;·&nbsp; {len(df):,} Members &nbsp;·&nbsp; Linear Regression Model
</div>
""", unsafe_allow_html=True)
