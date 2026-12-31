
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
    .block-container {
        padding-top: 1.6rem;
        padding-bottom: 2.2rem;
    }

    [data-testid="stMetric"] {
        background: rgba(128, 128, 128, 0.08);
        border: 1px solid rgba(128, 128, 128, 0.18);
        padding: 16px 18px;
        border-radius: 12px;
    }

    [data-testid="stMetricLabel"] p {
        font-size: 0.88rem;
    }

    [data-testid="stMetricValue"] {
        font-size: 1.8rem;
    }

    .eyebrow {
        text-transform: uppercase;
        letter-spacing: .12em;
        font-size: .72rem;
        font-weight: 700;
        opacity: .68;
    }

    .insight {
        border-left: 3px solid #D95D65;
        padding: 9px 14px;
        margin: 8px 0 14px 0;
        background: rgba(128,128,128,.07);
        border-radius: 0 8px 8px 0;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------- Data ----------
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
        energy["timestamp_local"],
        utc=True,
        errors="coerce"
    ).dt.tz_convert("America/New_York")

    for col in [
        "demand_mw",
        "forecast_mw",
        "generation_mw",
        "interchange_mw"
    ]:
        energy[col] = pd.to_numeric(
            energy[col],
            errors="coerce"
        )

    energy["demand_gw"] = (
        energy["demand_mw"] / 1000
    )

    energy["forecast_gw"] = (
        energy["forecast_mw"] / 1000
    )

    energy["month_name"] = (
        energy["timestamp_local"].dt.strftime("%b")
    )

    energy["date"] = (
        energy["timestamp_local"].dt.date
    )

    return energy, performance, sensitivity


try:

    df, performance, sensitivity = load_data()

except FileNotFoundError as exc:

    st.error(
        f"Required project data file was not found: {exc}"
    )

    st.stop()


valid = df.dropna(
    subset=["demand_mw"]
).copy()

if valid.empty:

    st.error(
        "No valid demand observations are available."
    )

    st.stop()


peak_row = valid.loc[
    valid["demand_mw"].idxmax()
]

peak_gw = (
    peak_row["demand_mw"] / 1000
)

average_gw = (
    valid["demand_mw"].mean() / 1000
)

completeness = (
    valid.shape[0] / df.shape[0] * 100
)

ordered = valid.dropna(subset=["timestamp_local"]).sort_values("timestamp_local")
# Do not treat changes across missing observations as hourly ramps.
consecutive = ordered["timestamp_local"].diff().eq(pd.Timedelta(hours=1))
max_ramp_mw = ordered["demand_mw"].diff().abs().where(consecutive).max()


# ---------- Sidebar ----------
st.sidebar.markdown(
    "## Market Information"
)

st.sidebar.write(
    "**Market:** PJM Interconnection"
)

st.sidebar.write(
    "**Data source:** U.S. EIA-930"
)

st.sidebar.write(
    "**Study period:** January–December 2025"
)

st.sidebar.divider()

st.sidebar.markdown(
    "### Dashboard guide"
)

st.sidebar.caption(
    "Explore historical electricity demand, compare forecast accuracy, "
    "and test hypothetical demand response thresholds."
)

st.sidebar.caption(
    "All timestamps are shown in Eastern Time (ET)."
)

st.sidebar.divider()

st.sidebar.caption(
    "Independent analytical portfolio project."
)


# ---------- Header ----------
st.markdown(
    '<div class="eyebrow">Energy market analytics • PJM • 2025</div>',
    unsafe_allow_html=True
)

st.title(
    "⚡ PJM Energy Market Intelligence"
)

st.markdown(
    "Electricity demand, load forecasting and demand response analytics"
)

st.caption(
    "A data-driven view of PJM system demand using hourly EIA-930 observations."
)


# ---------- KPI strip ----------
k1, k2, k3, k4 = st.columns(4)

k1.metric(
    "Observed peak demand",
    f"{peak_gw:,.2f} GW"
)

k2.metric(
    "Average demand",
    f"{average_gw:,.2f} GW"
)

k3.metric(
    "Hourly records",
    f"{len(df):,}"
)

k4.metric(
    "Demand completeness",
    f"{completeness:.2f}%"
)

st.divider()


# ---------- Executive overview ----------
st.subheader(
    "Executive market snapshot"
)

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

    st.markdown(
        "**What this dashboard answers**"
    )

    st.markdown(
        "- When does PJM experience its highest electricity demand?\n"
        "- How does the published forecast compare with a machine-learning model?\n"
        "- What is the detection-versus-false-alarm trade-off in a hypothetical DR scenario?"
    )


tab1, tab2, tab3 = st.tabs(
    [
        "Electricity Demand",
        "Forecast Performance",
        "Demand Response"
    ]
)


# ==================================================
# TAB 1: ELECTRICITY DEMAND
# ==================================================

with tab1:

    st.subheader(
        "Electricity demand trends"
    )

    st.caption(
        "Historical demand is displayed in gigawatts (GW); timestamps use Eastern Time."
    )

    daily = (
        df.set_index("timestamp_local")["demand_gw"]
        .resample("D")
        .agg(["mean", "max", "count", "size"])
        .reset_index()
    )

    # Handle incomplete days and daylight-saving transitions.
    daily.loc[
        daily["count"] != daily["size"],
        ["mean", "max"]
    ] = float("nan")

    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=daily["timestamp_local"],
            y=daily["mean"],
            name="Daily average",
            mode="lines",
            line=dict(
                color="#3B82F6",
                width=2
            ),
        )
    )

    fig.add_trace(
        go.Scatter(
            x=daily["timestamp_local"],
            y=daily["max"],
            name="Daily peak",
            mode="lines",
            line=dict(
                color="#F59E0B",
                width=2
            ),
        )
    )

    fig.update_layout(
        title="Daily average and peak demand",
        xaxis_title="Date (ET)",
        yaxis_title="Demand (GW)",
        hovermode="x unified",
        legend_title="Measure",
        margin=dict(
            l=10,
            r=10,
            t=55,
            b=10
        ),
    )

    st.plotly_chart(
        fig,
        width="stretch"
    )


    # Monthly demand
    left, right = st.columns(2)

    monthly = (
        valid.groupby("month")["demand_gw"]
        .max()
        .reindex(range(1, 13))
        .rename("peak_gw")
        .reset_index()
    )

    month_labels = [
        "Jan", "Feb", "Mar", "Apr",
        "May", "Jun", "Jul", "Aug",
        "Sep", "Oct", "Nov", "Dec"
    ]

    monthly["month_name"] = (
        monthly["month"].map(
            dict(enumerate(month_labels, 1))
        )
    )

    with left:

        fig_month = px.bar(
            monthly,
            x="month_name",
            y="peak_gw",
            labels={
                "month_name": "Month",
                "peak_gw": "Peak demand (GW)"
            },
            title="Monthly observed peak demand",
        )

        fig_month.update_layout(
            margin=dict(
                l=10,
                r=10,
                t=55,
                b=10
            ),
            showlegend=False
        )

        fig_month.update_yaxes(
            rangemode="tozero"
        )

        st.plotly_chart(
            fig_month,
            width="stretch"
        )


    # Hourly demand profile
    hourly = (
        valid.groupby(
            ["hour", "is_weekend"],
            dropna=False
        )["demand_gw"]
        .mean()
        .reset_index()
    )

    hourly["Day type"] = (
        hourly["is_weekend"].map(
            {
                True: "Weekend",
                False: "Weekday"
            }
        )
    )

    with right:

        fig_hour = px.line(
            hourly,
            x="hour",
            y="demand_gw",
            color="Day type",
            markers=True,
            labels={
                "hour": "Hour of day (ET)",
                "demand_gw": "Average demand (GW)"
            },
            title="Average hourly demand: weekday vs weekend",
        )

        fig_hour.update_layout(
            margin=dict(
                l=10,
                r=10,
                t=55,
                b=10
            ),
            legend_title=""
        )

        st.plotly_chart(
            fig_hour,
            width="stretch"
        )


    # Demand interpretation
    st.markdown(
        "**Demand profile interpretation**"
    )

    peak_month = int(
        valid.loc[
            valid["demand_mw"].idxmax(),
            "month"
        ]
    )

    st.write(
        f"The annual maximum occurred in {month_labels[peak_month - 1]}. "
        f"The largest absolute hour-to-hour demand movement in the valid series "
        f"was approximately {max_ramp_mw:,.0f} MW. These observations help identify "
        "periods for closer operational monitoring; they do not by themselves establish "
        "the cause of demand changes."
    )


# ==================================================
# TAB 2: FORECAST PERFORMANCE
# ==================================================

with tab2:

    st.subheader(
        "Load forecasting performance"
    )

    st.caption(
        "Models are evaluated on the chronological October–December 2025 test period "
        "using common valid observations."
    )

    metric_options = {
        "MAPE (%)": "MAPE_pct",
        "MAE (MW)": "MAE_MW",
        "RMSE (MW)": "RMSE_MW",
    }

    metric_label = st.selectbox(
        "Evaluation metric",
        list(metric_options.keys())
    )

    metric_col = metric_options[metric_label]

    fig_perf = px.bar(
        performance,
        x="model",
        y=metric_col,
        color="model",
        text=performance[metric_col].map(
            lambda x: f"{x:,.2f}"
        ),
        labels={
            "model": "Forecast approach",
            metric_col: metric_label
        },
        title=f"Forecast model comparison — {metric_label}",
    )

    fig_perf.update_traces(
        textposition="outside",
        cliponaxis=False
    )

    fig_perf.update_layout(
        showlegend=False,
        margin=dict(
            l=10,
            r=10,
            t=55,
            b=10
        )
    )

    st.plotly_chart(
        fig_perf,
        width="stretch"
    )


    # Performance table
    display_perf = performance.rename(
        columns={
            "model": "Model",
            "MAE_MW": "MAE (MW)",
            "RMSE_MW": "RMSE (MW)",
            "MAPE_pct": "MAPE (%)"
        }
    ).copy()

    st.dataframe(
        display_perf.round(2),
        width="stretch",
        hide_index=True
    )


    # Key findings
    baseline = performance.loc[
        performance["model"] == "Seasonal Naive"
    ]

    rf = performance.loc[
        performance["model"] == "Random Forest"
    ]

    published = performance.loc[
        performance["model"] == "Published Forecast"
    ]

    if (
        not baseline.empty
        and not rf.empty
        and not published.empty
    ):

        mae_gain = (
            1 - rf.iloc[0]["MAE_MW"]
            / baseline.iloc[0]["MAE_MW"]
        ) * 100

        rmse_gain = (
            1 - rf.iloc[0]["RMSE_MW"]
            / baseline.iloc[0]["RMSE_MW"]
        ) * 100

        st.markdown(
            "**Key findings**"
        )

        x1, x2, x3 = st.columns(3)

        x1.metric(
            "Random Forest MAE improvement",
            f"{mae_gain:.2f}%",
            "vs Seasonal Naive"
        )

        x2.metric(
            "Random Forest RMSE improvement",
            f"{rmse_gain:.2f}%",
            "vs Seasonal Naive"
        )

        x3.metric(
            "Published Forecast MAPE",
            f"{published.iloc[0]['MAPE_pct']:.2f}%"
        )


    # Forecast interpretation
    st.markdown(
        '<div class="insight"><b>Interpretation:</b> Random Forest improves on the '
        'seasonal-naive baseline in this test, while the published forecast has the '
        'lowest reported error among the three approaches. This is a comparison of '
        'forecast performance, not proof that one method will remain best in other periods.</div>',
        unsafe_allow_html=True,
    )


    # Actual vs forecast
    st.markdown(
        "**Actual demand vs published forecast**"
    )

    forecast_df = df.dropna(
        subset=[
            "demand_mw",
            "forecast_mw",
            "timestamp_local"
        ]
    ).copy()

    date_min = (
        forecast_df["timestamp_local"].min().date()
    )

    date_max = (
        forecast_df["timestamp_local"].max().date()
    )

    date_range = st.date_input(
        "Select date range (ET)",
        value=(date_min, date_max),
        min_value=date_min,
        max_value=date_max,
    )

    if (
        isinstance(date_range, tuple)
        and len(date_range) == 2
    ):

        start_date, end_date = date_range

        view = forecast_df[
            (forecast_df["date"] >= start_date)
            & (forecast_df["date"] <= end_date)
        ]

    else:

        view = forecast_df.iloc[0:0]
        st.caption("Select both a start and end date to display the series.")


    if not view.empty:

        plot_view = view.sort_values(
            "timestamp_local"
        )

        fig_actual = go.Figure()

        fig_actual.add_trace(
            go.Scatter(
                x=plot_view["timestamp_local"],
                y=plot_view["demand_gw"],
                name="Actual demand",
                line=dict(
                    color="#3B82F6",
                    width=1.8
                ),
            )
        )

        fig_actual.add_trace(
            go.Scatter(
                x=plot_view["timestamp_local"],
                y=plot_view["forecast_gw"],
                name="Published forecast",
                line=dict(
                    color="#F59E0B",
                    width=1.6
                ),
            )
        )

        fig_actual.update_layout(
            xaxis_title="Date (ET)",
            yaxis_title="Demand (GW)",
            hovermode="x unified",
            margin=dict(
                l=10,
                r=10,
                t=20,
                b=10
            ),
        )

        st.plotly_chart(
            fig_actual,
            width="stretch"
        )

    else:

        st.info(
            "No observations are available for the selected date range."
        )


    st.caption(
        "Model limitation: the Random Forest model did not include weather or "
        "additional operational inputs. The evaluation uses the project's existing "
        "chronological train/test split."
    )


# ==================================================
# TAB 3: DEMAND RESPONSE
# ==================================================

with tab3:

    st.subheader(
        "Demand response sensitivity"
    )

    st.caption(
        "Hypothetical dispatch simulation using 100 MW of flexible load. "
        "This is not an actual PJM or Voltus dispatch instruction."
    )


    # Forecasting approach selection
    model_options = (
        sensitivity["model"]
        .dropna()
        .unique()
        .tolist()
    )

    selected_model = st.selectbox(
        "Forecasting approach",
        model_options,
        index=model_options.index("Published Forecast") if "Published Forecast" in model_options else 0
    )

    model_sensitivity = sensitivity[
        sensitivity["model"] == selected_model
    ].copy()

    margins = sorted(
        model_sensitivity["safety_margin_mw"]
        .dropna()
        .unique()
        .tolist()
    )

    selected_margin = st.select_slider(
        "Forecast safety margin (MW)",
        options=margins,
        value=7500 if 7500 in margins else margins[0],
    )

    selected = model_sensitivity[
        model_sensitivity["safety_margin_mw"]
        == selected_margin
    ].iloc[0]


    # Demand response KPIs
    d1, d2, d3, d4 = st.columns(4)

    d1.metric(
        "Recall",
        "—" if pd.isna(selected["recall_pct"])
        else f"{selected['recall_pct']:.2f}%"
    )

    d2.metric(
        "Dispatch hours",
        f"{int(selected['dispatch_hours']):,}"
    )

    d3.metric(
        "False alarms",
        f"{int(selected['false_alarms']):,}"
    )

    d4.metric(
        "Estimated load reduction",
        f"{selected['reduction_mwh']:,.0f} MWh"
    )


    # Selected scenario details
    st.markdown(
        "**Selected scenario details**"
    )

    details = pd.DataFrame(
        [{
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
        }]
    )

    st.dataframe(
        details.round(2),
        width="stretch",
        hide_index=True
    )


    # Recall vs false alarms
    fig_dr = px.line(
        model_sensitivity.sort_values(
            "safety_margin_mw"
        ),
        x="false_alarms",
        y="recall_pct",
        markers=True,
        hover_data=[
            "safety_margin_mw",
            "dispatch_hours",
            "missed_hours"
        ],
        labels={
            "false_alarms": "False alarms",
            "recall_pct": "Recall (%)"
        },
        title=f"Recall vs false alarms — {selected_model}",
    )

    fig_dr.update_layout(
        margin=dict(
            l=10,
            r=10,
            t=55,
            b=10
        )
    )

    st.plotly_chart(
        fig_dr,
        width="stretch"
    )


    # Cross-model comparison
    st.markdown(
        "**Cross-model comparison at 7,500 MW safety margin**"
    )

    comparison = sensitivity[
        sensitivity["safety_margin_mw"] == 7500
    ].copy()

    comparison = comparison[
        [
            "model",
            "dispatch_hours",
            "correct_dispatches",
            "false_alarms",
            "missed_hours",
            "recall_pct",
            "reduction_mwh"
        ]
    ].rename(
        columns={
            "model": "Forecast approach",
            "dispatch_hours": "Dispatch hours",
            "correct_dispatches": "Correct dispatches",
            "false_alarms": "False alarms",
            "missed_hours": "Missed hours",
            "recall_pct": "Recall (%)",
            "reduction_mwh": "Estimated reduction (MWh)",
        }
    )

    st.dataframe(
        comparison.round(2),
        width="stretch",
        hide_index=True
    )


    # ==================================================
    # DEMAND RESPONSE ECONOMICS
    # ==================================================

    st.markdown(
        "### Commercial value scenario"
    )

    st.caption(
        "Illustrative economics for the selected historical test-window scenario. "
        "These are user-adjustable assumptions, not observed PJM prices, market "
        "settlement rates, customer contracts, or actual Voltus revenue."
    )


    # Economic assumptions
    econ_a, econ_b, econ_c = st.columns(3)

    with econ_a:

        value_per_mwh = st.number_input(
            "Illustrative avoided energy value ($/MWh)",
            min_value=0.0,
            max_value=5000.0,
            value=50.0,
            step=5.0,
            help=(
                "Scenario input only. Replace with matched PJM hourly LMP "
                "or a documented avoided-cost value for a market-backed case."
            )
        )

    with econ_b:

        activation_cost = st.number_input(
            "Activation cost ($/MWh)",
            min_value=0.0,
            max_value=5000.0,
            value=10.0,
            step=1.0,
            help=(
                "Illustrative variable operating cost per curtailed MWh."
            )
        )

    with econ_c:

        customer_incentive = st.number_input(
            "Customer incentive ($/MWh)",
            min_value=0.0,
            max_value=5000.0,
            value=20.0,
            step=1.0,
            help=(
                "Illustrative payment or incentive to participating customers "
                "per curtailed MWh."
            )
        )


    fixed_program_cost = st.number_input(
        "Fixed program cost for this test window ($)",
        min_value=0.0,
        max_value=100000000.0,
        value=0.0,
        step=1000.0,
        help=(
            "Optional fixed operating, technology, or administration cost "
            "allocated to the selected evaluation window."
        )
    )


    # Economic calculations
    evaluated_mwh = float(
        selected["reduction_mwh"]
    )
    st.caption(
        "This scenario assumes the same avoided value for every modeled curtailed "
        "MWh, including false-alarm dispatches. It does not demonstrate that "
        "those hours would actually realize the assumed value."
    )

    gross_value = (
        evaluated_mwh * value_per_mwh
    )

    variable_cost = (
        evaluated_mwh
        * (activation_cost + customer_incentive)
    )

    net_value = (
        gross_value
        - variable_cost
        - fixed_program_cost
    )


    # Break-even calculation
    if evaluated_mwh > 0:

        breakeven_value = (
            activation_cost
            + customer_incentive
            + fixed_program_cost / evaluated_mwh
        )

    else:

        breakeven_value = None


    # Economic KPIs
    e1, e2, e3, e4 = st.columns(4)

    e1.metric(
        "Estimated curtailed energy",
        f"{evaluated_mwh:,.0f} MWh"
    )

    e2.metric(
        "Illustrative gross value",
        f"${gross_value:,.0f}"
    )

    e3.metric(
        "Illustrative total costs",
        f"${variable_cost + fixed_program_cost:,.0f}"
    )

    e4.metric(
        "Illustrative net value",
        f"${net_value:,.0f}",
        delta=(
            "Positive scenario"
            if net_value >= 0
            else "Negative scenario"
        ),
        delta_color=(
            "normal"
            if net_value >= 0
            else "inverse"
        )
    )


    # Break-even analysis
    if breakeven_value is not None:

        st.markdown(
            f"**Break-even avoided energy value: "
            f"${breakeven_value:,.2f}/MWh**"
        )

    else:

        st.warning(
            "No curtailed energy is recorded for this selected "
            "scenario. Break-even cannot be calculated."
        )


    # Sensitivity analysis
    curve_floor = max(
        0.0,
        activation_cost + customer_incentive
    )

    curve_ceiling = (
        curve_floor + 200.0
    )

    value_grid = list(
        range(
            int(curve_floor),
            int(curve_ceiling) + 1,
            5
        )
    )

    if not value_grid:

        value_grid = [
            curve_floor,
            curve_ceiling
        ]


    economics_curve = pd.DataFrame(
        {
            "Avoided energy value ($/MWh)": value_grid
        }
    )

    economics_curve["Illustrative net value ($)"] = (
        evaluated_mwh
        * (
            economics_curve["Avoided energy value ($/MWh)"]
            - activation_cost
            - customer_incentive
        )
        - fixed_program_cost
    )


    # Net value chart
    fig_econ = px.line(
        economics_curve,
        x="Avoided energy value ($/MWh)",
        y="Illustrative net value ($)",
        markers=True,
        title="Net Value Sensitivity to Avoided Energy Value"
    )

    fig_econ.add_hline(
        y=0,
        line_dash="dash",
        line_color="#D95D65"
    )

    if breakeven_value is not None:

        fig_econ.add_vline(
            x=breakeven_value,
            line_dash="dot",
            line_color="#16A34A",
            annotation_text="Break-even"
        )

    fig_econ.update_layout(
        margin=dict(
            l=10,
            r=10,
            t=55,
            b=10
        )
    )

    st.plotly_chart(
        fig_econ,
        width="stretch"
    )


    # Economics disclaimer
    st.info(
        "Scope and limitations: this calculation values modeled curtailed MWh "
        "using a user-entered avoided-value assumption. It does not calculate "
        "PJM capacity payments, ancillary-service revenue, performance penalties, "
        "locational settlement, taxes, customer baseline adjustments, or actual "
        "program profitability. The dispatch sensitivity is based on the project's "
        "historical evaluation window, not a full-year operating forecast."
    )


    # Demand response analytical warning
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
