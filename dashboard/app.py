from pathlib import Path

import streamlit as st
import pandas as pd
import plotly.express as px

BASE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = BASE_DIR / "data" / "processed"
REPORT_DIR = BASE_DIR / "reports"

st.set_page_config(
    page_title="PJM Energy Market Intelligence",
    page_icon="⚡",
    layout="wide"
)

# Load datasets
@st.cache_data
def load_data():
    energy = pd.read_csv(
        DATA_DIR / "pjm_energy_2025_clean.csv"
    )

    performance = pd.read_csv(
        REPORT_DIR / "forecast_model_performance.csv"
    )

    sensitivity = pd.read_csv(
        REPORT_DIR / "dispatch_sensitivity.csv"
    )

    energy["timestamp_local"] = pd.to_datetime(
        energy["timestamp_local"], utc=True
    ).dt.tz_convert("America/New_York")

    energy["demand_gw"] = energy["demand_mw"] / 1000

    return energy, performance, sensitivity

df, performance, sensitivity = load_data()

# Dashboard header
st.title("⚡ PJM Energy Market Intelligence")
st.caption(
    "Electricity Demand, Load Forecasting "
    "& Demand Response | 2025"
)

st.sidebar.header("Market Information")
st.sidebar.write("**Market:** PJM Interconnection")
st.sidebar.write("**Data Source:** U.S. EIA-930")
st.sidebar.write("**Period:** January–December 2025")

# Annual KPIs
c1, c2, c3, c4 = st.columns(4)

c1.metric(
    "Peak Demand",
    f"{df['demand_gw'].max():.2f} GW"
)

c2.metric(
    "Average Demand",
    f"{df['demand_gw'].mean():.2f} GW"
)

c3.metric(
    "Hourly Records",
    f"{len(df):,}"
)

c4.metric(
    "Demand Completeness",
    f"{df['demand_mw'].notna().mean() * 100:.2f}%"
)
# Dashboard tabs
tab1, tab2, tab3 = st.tabs([
    "Electricity Demand",
    "Forecast Performance",
    "Demand Response"
])
# Dashboard tabs
tab1, tab2, tab3 = st.tabs([
    "Electricity Demand",
    "Forecast Performance",
    "Demand Response"
])

with tab1:

    st.subheader("Electricity Demand Trends")

    daily = (
        df.set_index("timestamp_local")
        ["demand_gw"]
        .resample("D")
        .agg(["mean", "max", "count", "size"])
        .reset_index()
    )

    daily.loc[
        daily["count"] != daily["size"],
        ["mean", "max"]
    ] = float("nan")

    fig = px.line(
        daily,
        x="timestamp_local",
        y=["mean", "max"],
        labels={
            "timestamp_local": "Date",
            "value": "Demand (GW)"
        },
        title="Daily Average and Peak Demand",
        color_discrete_sequence=[
            "#2563EB", "#F59E0B"
        ]
    )

    st.plotly_chart(fig)

    monthly = (
        df.groupby("month")["demand_gw"]
        .max()
        .reset_index()
    )

    fig = px.bar(
        monthly,
        x="month",
        y="demand_gw",
        title="Monthly Observed Peak Demand",
        color_discrete_sequence=["#2563EB"]
    )

    st.plotly_chart(fig)

    hourly = (
        df.groupby(["hour", "is_weekend"])
        ["demand_gw"]
        .mean()
        .reset_index()
    )

    hourly["day_type"] = hourly["is_weekend"].map({
        True: "Weekend",
        False: "Weekday"
    })

    fig = px.line(
        hourly,
        x="hour",
        y="demand_gw",
        color="day_type",
        markers=True,
        title="Weekday vs Weekend Demand"
    )

    st.plotly_chart(fig)

with tab2:

    st.subheader("Load Forecasting Evaluation")

    metric = st.selectbox(
        "Select evaluation metric",
        ["MAPE_pct", "MAE_MW", "RMSE_MW"]
    )

    fig = px.bar(
        performance,
        x="model",
        y=metric,
        color="model",
        title="Forecast Model Comparison"
    )

    st.plotly_chart(fig)

    st.dataframe(
        performance.round(2),
        hide_index=True
    )

    st.caption(
        "Chronological test period: "
        "October–December 2025. "
        "Evaluation uses common valid observations."
    )

with tab3:

    st.subheader("Demand Response Sensitivity")

    model = st.selectbox(
        "Select forecasting model",
        sensitivity["model"].unique()
    )

    margin = st.select_slider(
        "Safety Margin (MW)",
        options=[0, 2500, 5000, 7500, 10000],
        value=7500
    )

    selected = sensitivity[
        (sensitivity["model"] == model)
        & (sensitivity["safety_margin_mw"] == margin)
    ].iloc[0]

    a, b, c, d = st.columns(4)

    a.metric(
        "Recall",
        f"{selected['recall_pct']:.2f}%"
    )

    b.metric(
        "Dispatch Hours",
        int(selected["dispatch_hours"])
    )

    c.metric(
        "False Alarms",
        int(selected["false_alarms"])
    )

    d.metric(
        "Peak Reduction",
        f"{selected['peak_reduction_mw']:.0f} MW"
    )

    fig = px.line(
        sensitivity,
        x="false_alarms",
        y="recall_pct",
        color="model",
        markers=True,
        hover_data=["safety_margin_mw"],
        title="Recall vs False Alarm Trade-off"
    )

    st.plotly_chart(fig)

    st.dataframe(
        sensitivity.round(2),
        hide_index=True
    )

    st.info(
        "Exploratory simulation assuming "
        "100 MW of flexible load. "
        "Results do not represent actual Voltus "
        "dispatch rules or customer settlements."
    )

st.divider()

st.caption(
    "Independent Energy Analytics Portfolio Project | "
    "Source: U.S. Energy Information Administration"
)
