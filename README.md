# PJM Energy Market Intelligence
### Electricity Demand Forecasting & Demand Response Analytics

## Project Overview

This independent energy analytics project examines hourly electricity demand in the PJM electricity market using historical data from the U.S. Energy Information Administration (EIA-930) for 2025.

The project integrates Python, PostgreSQL, machine learning, and interactive business intelligence to evaluate electricity demand patterns, forecasting accuracy, and potential demand response strategies.

## Business Objectives

- Identify seasonal and hourly electricity demand patterns.
- Analyze peak demand and rapid load changes.
- Evaluate published electricity demand forecasts.
- Develop a machine learning forecasting model.
- Simulate forecast-based demand response decisions.
- Assess the trade-off between event detection and unnecessary dispatches.

## Dataset

- Source: U.S. Energy Information Administration (EIA-930)
- Market: PJM Interconnection
- Period: January–December 2025
- Frequency: Hourly
- Total observations: 8,760
- Valid demand observations: 8,735
- Demand data completeness: 99.71%

Source: https://www.eia.gov/electricity/930-content/about.html

## Key Findings

- The observed annual peak demand reached 160.56 GW on June 23, 2025, at 5 PM Eastern Time.
- Average electricity demand was 96.30 GW.
- June through August accounted for approximately 83.75% of historical high-demand hours.
- The maximum observed hourly demand increase was 8,446 MW.

## Forecasting Performance

| Model | MAE (MW) | RMSE (MW) | MAPE |
|---|---:|---:|---:|
| Seasonal Naive | 6,666.89 | 8,998.20 | 6.91% |
| Random Forest | 6,059.78 | 7,882.52 | 6.34% |
| Published Forecast | 2,865.34 | 3,527.83 | 3.08% |

Random Forest reduced MAE by 9.11% and RMSE by 12.4% compared with the seasonal naive baseline.

The model was trained using January–September data and evaluated chronologically using October–December data on common valid observations. Weather and additional operational inputs were not included.

## Demand Response Simulation

The project evaluates hypothetical dispatch decisions assuming 100 MW of flexible load.

An exploratory sensitivity analysis using the published forecast found that a 7,500 MW forecast safety margin detected five of six observed high-demand hours, achieving 83.33% recall with 11 false alarms.

## Business Recommendations

- Investigate summer preparedness and flexible load availability.
- Include temperature and weather forecasts in future predictive models.
- Evaluate peak-event detection alongside conventional forecasting metrics.
- Validate dispatch thresholds on independent historical periods.

## Technical Skills

- Python: Pandas, NumPy, Scikit-learn
- SQL: PostgreSQL, CTEs, Window Functions
- Visualization: Matplotlib, Seaborn, Plotly
- Interactive Dashboard: Streamlit
- Time Series Analysis
- Data Quality Management
- Predictive Analytics

## Dashboard

The interactive dashboard contains three analytical sections:

- Electricity Demand
- Forecast Performance
- Demand Response

Run locally:

`pip install -r requirements.txt`

`streamlit run dashboard/app.py`

## Limitations

This project is an independent portfolio case study. Demand response capacity and activation thresholds are hypothetical assumptions. The simulations do not represent actual Voltus operations, market settlement rules, or customer compensation.

The sensitivity analysis requires independent validation before any operational implementation.