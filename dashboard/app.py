from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

BASE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = BASE_DIR / "data" / "processed"
REPORT_DIR = BASE_DIR / "reports"

st.set_page_config(
    page_title="PJM Energy Market Intelligence",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------- Visual system ----------
st.markdown(
    """
    <style>
    .block-container {padding-top: 1.6rem; padding-bottom: 2.2rem;}
    [data-testid="stMetric"] {
        background: rgba(128, 128, 128, 0.08);
        border: 1px solid rgba(128, 128, 128, 0.18);
        padding: 16px 18px;
        border-radius: 12px;
    }
    [data-testid="stMetricLabel"] p {font-size: 0.88rem;}
    [data-testid="stMetricValue"] {font-size: 1.8rem;}
    .eyebrow {
        text-transform: uppercase; letter-spacing: .12em;
        font-size: .72rem; font-weight: 700; opacity: .68;
    }
    .insight {
        border-left: 3px solid #D95D65;
        padding: 9px 14px; margin: 8px 0 14px 0;
        background: rgba(128,128,128,.07); border-radius: 0 8px 8px 0;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ---------- Data ----------
@st.cache_data
def load_data():
    energy = pd.read_csv(DATA_DIR / "pjm_energy_2025_clean.csv")
    performance = pd.read_csv(REPORT_DIR / "forecast_model_performance.csv")
    sensitivity = pd.read_csv(REPORT_DIR / "dispatch_sensitivity.csv")

    energy["timestamp_local"] = pd.to_datetime(
        energy["timestamp_local"], utc=True, errors="coerce"
    ).dt.tz_convert("America/New_York")
    for col in ["demand_mw", "forecast_mw", "generation_mw", "interchange_mw"]:
        energy[col] = pd.to_numeric(energy[col], errors="coerce")
    energy["demand_gw"] = energy["demand_mw"] / 1000
    energy["forecast_gw"] = energy["forecast_mw"] / 1000
    energy["month_name"] = energy["timestamp_local"].dt.strftime("%b")
    energy["date"] = energy["timestamp_local"].dt.date
    return energy, performance, sensitivity


try:
    df, performance, sensitivity = load_data()
except FileNotFoundError as exc:
    st.error(f"Required project data file was not found: {exc}")
    st.stop()

valid = df.dropna(subset=["demand_mw"]).copy()
if valid.empty:
    st.error("No valid demand observations are available.")
    st.stop()

peak_row = valid.loc[valid["demand_mw"].idxmax()]
peak_gw = peak_row["demand_mw"] / 1000
average_gw = valid["demand_mw"].mean() / 1000
completeness = valid.shape[0] / df.shape[0] * 100
max_ramp_mw = valid.sort_values("timestamp_local")["demand_mw"].diff().abs().max()

# ---------- Sidebar ----------
st.sidebar.markdown("## Market Information")
st.sidebar.write("**Market:** PJM Interconnection")
st.sidebar.write("**Data source:** U.S. EIA-930")
st.sidebar.write("**Study period:** January–December 2025")
st.sidebar.divider()
st.sidebar.markdown("### Dashboard guide")
st.sidebar.caption(
    "Explore historical electricity demand, compare forecast accuracy, "
    "and test hypothetical demand response thresholds."
)
st.sidebar.caption("All timestamps are shown in Eastern Time (ET).")
st.sidebar.divider()
st.sidebar.caption("Independent analytical portfolio project.")

# ---------- Header ----------
st.markdown('<div class="eyebrow">Energy market analytics • PJM • 2025</div>', unsafe_allow_html=True)
st.title("⚡ PJM Energy Market Intelligence")
st.markdown(
    "Electricity demand, load forecasting and demand response analytics"
)
st.caption(
    "A data-driven view of PJM system demand using hourly EIA-930 observations."
)

# ---------- KPI strip ----------
k1, k2, k3, k4 = st.columns(4)
k1.metric("Observed peak demand", f"{peak_gw:,.2f} GW")
k2.metric("Average demand", f"{average_gw:,.2f} GW")
k3.metric("Hourly records", f"{len(df):,}")
k4.metric("Demand completeness", f"{completeness:.2f}%")

st.divider()

# ---------- Executive overview ----------
st.subheader("Executive market snapshot")
a, b = st.columns([1.35, 1])
with a:
    st.markdown(
        f"""
        <div class="insight">
        <b>Peak demand observation</b><br>
        The highest recorded demand was <b>{peak_gw:.2f} GW</b>,
        observed on <b>{peak_row['timestamp_local'].strftime('%d %B %Y, %I:%M %p ET')}</b>.
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown(
        f"""
        <div class="insight">
        <b>Data coverage</b><br>
        The dataset contains <b>{len(df):,}</b> hourly records, with
        <b>{valid.shape[0]:,}</b> valid demand observations
        ({completeness:.2f}% completeness).
        </div>
        """,
        unsafe_allow_html=True,
    )
with b:
    st.markdown("**What this dashboard answers**")
    st.markdown(
        "- When does PJM experience its highest electricity demand?\n"
        "- How does the published forecast compare with a machine-learning model?\n"
        "- What is the detection-versus-false-alarm trade-off in a hypothetical DR scenario?"
    )

tab1, tab2, tab3 = st.tabs(
    ["Electricity Demand", "Forecast Performance", "Demand Response"]
)

# ---------- Tab 1: Demand ----------
with tab1:
    st.subheader("Electricity demand trends")
    st.caption("Historical demand is displayed in gigawatts (GW); timestamps use Eastern Time.")

    daily = (
        df.set_index("timestamp_local")["demand_gw"]
        .resample("D")
        .agg(["mean", "max", "count", "size"])
        .reset_index()
    )
    # Compare valid observations with source rows, not a fixed 24-hour rule.
    # This correctly handles daylight-saving transition days in Eastern Time.
    daily.loc[daily["count"] != daily["size"], ["mean", "max"]] = float("nan")

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=daily["timestamp_local"], y=daily["mean"], name="Daily average",
        mode="lines", line=dict(color="#3B82F6", width=2),
    ))
    fig.add_trace(go.Scatter(
        x=daily["timestamp_local"], y=daily["max"], name="Daily peak",
        mode="lines", line=dict(color="#F59E0B", width=2),
    ))
    fig.update_layout(
        title="Daily average and peak demand",
        xaxis_title="Date (ET)", yaxis_title="Demand (GW)",
        hovermode="x unified", legend_title="Measure",
        margin=dict(l=10, r=10, t=55, b=10),
    )
    st.plotly_chart(fig, use_container_width=True)

    left, right = st.columns(2)
    monthly = (
        valid.groupby("month")["demand_gw"].max().reindex(range(1, 13))
        .rename("peak_gw").reset_index()
    )
    month_labels = ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
                    "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    monthly["month_name"] = monthly["month"].map(dict(enumerate(month_labels, 1)))
    with left:
        fig_month = px.bar(
            monthly, x="month_name", y="peak_gw",
            labels={"month_name": "Month", "peak_gw": "Peak demand (GW)"},
            title="Monthly observed peak demand",
        )
        fig_month.update_layout(margin=dict(l=10, r=10, t=55, b=10), showlegend=False)
        fig_month.update_yaxes(rangemode="tozero")
        st.plotly_chart(fig_month, use_container_width=True)

    hourly = (
        valid.groupby(["hour", "is_weekend"], dropna=False)["demand_gw"]
        .mean().reset_index()
    )
    hourly["Day type"] = hourly["is_weekend"].map({True: "Weekend", False: "Weekday"})
    with right:
        fig_hour = px.line(
            hourly, x="hour", y="demand_gw", color="Day type", markers=True,
            labels={"hour": "Hour of day (ET)", "demand_gw": "Average demand (GW)"},
            title="Average hourly demand: weekday vs weekend",
        )
        fig_hour.update_layout(margin=dict(l=10, r=10, t=55, b=10), legend_title="")
        st.plotly_chart(fig_hour, use_container_width=True)

    st.markdown("**Demand profile interpretation**")
    peak_month = int(valid.loc[valid["demand_mw"].idxmax(), "month"])
    st.write(
        f"The annual maximum occurred in {month_labels[peak_month - 1]}. "
        f"The largest absolute hour-to-hour demand movement in the valid series "
        f"was approximately {max_ramp_mw:,.0f} MW. These observations help identify "
        "periods for closer operational monitoring; they do not by themselves establish "
        "the cause of demand changes."
    )

# ---------- Tab 2: Forecast ----------
with tab2:
    st.subheader("Load forecasting performance")
    st.caption(
        "Models are evaluated on the chronological October–December 2025 test period "
        "using common valid observations."
    )

    metric_options = {
        "MAPE (%)": "MAPE_pct",
        "MAE (MW)": "MAE_MW",
        "RMSE (MW)": "RMSE_MW",
    }
    metric_label = st.selectbox("Evaluation metric", list(metric_options.keys()))
    metric_col = metric_options[metric_label]
    fig_perf = px.bar(
        performance, x="model", y=metric_col, color="model",
        text=performance[metric_col].map(lambda x: f"{x:,.2f}"),
        labels={"model": "Forecast approach", metric_col: metric_label},
        title=f"Forecast model comparison — {metric_label}",
    )
    fig_perf.update_traces(textposition="outside", cliponaxis=False)
    fig_perf.update_layout(showlegend=False, margin=dict(l=10, r=10, t=55, b=10))
    st.plotly_chart(fig_perf, use_container_width=True)

    display_perf = performance.rename(columns={
        "model": "Model", "MAE_MW": "MAE (MW)",
        "RMSE_MW": "RMSE (MW)", "MAPE_pct": "MAPE (%)"
    }).copy()
    st.dataframe(display_perf.round(2), use_container_width=True, hide_index=True)

    baseline = performance.loc[performance["model"] == "Seasonal Naive"]
    rf = performance.loc[performance["model"] == "Random Forest"]
    published = performance.loc[performance["model"] == "Published Forecast"]
    if not baseline.empty and not rf.empty and not published.empty:
        mae_gain = (1 - rf.iloc[0]["MAE_MW"] / baseline.iloc[0]["MAE_MW"]) * 100
        rmse_gain = (1 - rf.iloc[0]["RMSE_MW"] / baseline.iloc[0]["RMSE_MW"]) * 100
        st.markdown("**Key findings**")
        x1, x2, x3 = st.columns(3)
        x1.metric("Random Forest MAE improvement", f"{mae_gain:.2f}%", "vs Seasonal Naive")
        x2.metric("Random Forest RMSE improvement", f"{rmse_gain:.2f}%", "vs Seasonal Naive")
        x3.metric("Published Forecast MAPE", f"{published.iloc[0]['MAPE_pct']:.2f}%")

    st.markdown(
        '<div class="insight"><b>Interpretation:</b> Random Forest improves on the '
        'seasonal-naive baseline in this test, while the published forecast has the '
        'lowest reported error among the three approaches. This is a comparison of '
        'forecast performance, not proof that one method will remain best in other periods.</div>',
        unsafe_allow_html=True,
    )

    st.markdown("**Actual demand vs published forecast**")
    forecast_df = df.dropna(subset=["demand_mw", "forecast_mw", "timestamp_local"]).copy()
    date_min = forecast_df["timestamp_local"].min().date()
    date_max = forecast_df["timestamp_local"].max().date()
    date_range = st.date_input(
        "Select date range (ET)", value=(date_min, date_max),
        min_value=date_min, max_value=date_max,
    )
    if isinstance(date_range, tuple) and len(date_range) == 2:
        start_date, end_date = date_range
        view = forecast_df[
            (forecast_df["date"] >= start_date) & (forecast_df["date"] <= end_date)
        ]
    else:
        view = forecast_df[forecast_df["date"] == date_range]
    if not view.empty:
        # Limit plotted points for responsiveness while preserving the selected period.
        plot_view = view.sort_values("timestamp_local")
        fig_actual = go.Figure()
        fig_actual.add_trace(go.Scatter(
            x=plot_view["timestamp_local"], y=plot_view["demand_gw"],
            name="Actual demand", line=dict(color="#3B82F6", width=1.8),
        ))
        fig_actual.add_trace(go.Scatter(
            x=plot_view["timestamp_local"], y=plot_view["forecast_gw"],
            name="Published forecast", line=dict(color="#F59E0B", width=1.6),
        ))
        fig_actual.update_layout(
            xaxis_title="Date (ET)", yaxis_title="Demand (GW)",
            hovermode="x unified", margin=dict(l=10, r=10, t=20, b=10),
        )
        st.plotly_chart(fig_actual, use_container_width=True)
    else:
        st.info("No observations are available for the selected date range.")

    st.caption(
        "Model limitation: the Random Forest model did not include weather or "
        "additional operational inputs. The evaluation uses the project's existing "
        "chronological train/test split."
    )

# ---------- Tab 3: Demand response ----------
with tab3:
    st.subheader("Demand response sensitivity")
    st.caption(
        "Hypothetical dispatch simulation using 100 MW of flexible load. "
        "This is not an actual PJM or Voltus dispatch instruction."
    )

    model_options = sensitivity["model"].dropna().unique().tolist()
    selected_model = st.selectbox("Forecasting approach", model_options)
    model_sensitivity = sensitivity[sensitivity["model"] == selected_model].copy()
    margins = sorted(model_sensitivity["safety_margin_mw"].dropna().unique().tolist())
    selected_margin = st.select_slider(
        "Forecast safety margin (MW)", options=margins,
        value=7500 if 7500 in margins else margins[0],
    )
    selected = model_sensitivity[
        model_sensitivity["safety_margin_mw"] == selected_margin
    ].iloc[0]

    d1, d2, d3, d4 = st.columns(4)
    d1.metric("Recall", "—" if pd.isna(selected["recall_pct"]) else f"{selected['recall_pct']:.2f}%")
    d2.metric("Dispatch hours", f"{int(selected['dispatch_hours']):,}")
    d3.metric("False alarms", f"{int(selected['false_alarms']):,}")
    d4.metric("Estimated load reduction", f"{selected['reduction_mwh']:,.0f} MWh")

    st.markdown("**Selected scenario details**")
    details = pd.DataFrame([{
        "Forecast approach": selected_model,
        "Safety margin (MW)": selected_margin,
        "Dispatch trigger (MW)": selected["dispatch_trigger_mw"],
        "Correct dispatches": selected["correct_dispatches"],
        "False alarms": selected["false_alarms"],
        "Missed high-demand hours": selected["missed_hours"],
        "Precision (%)": selected["precision_pct"],
        "Recall (%)": selected["recall_pct"],
        "Estimated reduction (MWh)": selected["reduction_mwh"],
        "Peak reduction (MW)": selected["peak_reduction_mw"],
    }])
    st.dataframe(details.round(2), use_container_width=True, hide_index=True)

    fig_dr = px.line(
        model_sensitivity.sort_values("safety_margin_mw"),
        x="false_alarms", y="recall_pct", markers=True,
        hover_data=["safety_margin_mw", "dispatch_hours", "missed_hours"],
        labels={"false_alarms": "False alarms", "recall_pct": "Recall (%)"},
        title=f"Recall vs false alarms — {selected_model}",
    )
    fig_dr.update_layout(margin=dict(l=10, r=10, t=55, b=10))
    st.plotly_chart(fig_dr, use_container_width=True)

    st.markdown("**Cross-model comparison at 7,500 MW safety margin**")
    comparison = sensitivity[sensitivity["safety_margin_mw"] == 7500].copy()
    comparison = comparison[[
        "model", "dispatch_hours", "correct_dispatches",
        "false_alarms", "missed_hours", "recall_pct", "reduction_mwh"
    ]].rename(columns={
        "model": "Forecast approach", "dispatch_hours": "Dispatch hours",
        "correct_dispatches": "Correct dispatches", "false_alarms": "False alarms",
        "missed_hours": "Missed hours", "recall_pct": "Recall (%)",
        "reduction_mwh": "Estimated reduction (MWh)",
    })
    st.dataframe(comparison.round(2), use_container_width=True, hide_index=True)

    st.warning(
        "At a 7,500 MW margin, the project's existing sensitivity results show "
        "different outcomes by forecast approach: the Published Forecast detects "
        "5 of 6 observed high-demand hours (83.33% recall) with 11 false alarms, "
        "while Random Forest records 0% recall and 31 false alarms. These are "
        "exploratory historical results and require independent validation."
    )

# ---------- Footer ----------
st.divider()
st.caption(
    "Independent Energy Analytics Portfolio Project | Data: U.S. EIA-930 | "
    "PJM Interconnection | Study period: 2025"
)
