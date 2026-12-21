from pathlib import Path
import pandas as pd

BASE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = BASE_DIR / "data" / "processed"
REPORT_DIR = BASE_DIR / "reports"

# Load historical and forecasting data
historical = pd.read_csv(
    DATA_DIR / "pjm_energy_2025_clean.csv"
)

forecast = pd.read_csv(
    DATA_DIR / "pjm_forecast_results.csv"
)

# Define high-demand threshold using training data only
training = historical[
    historical["month"] <= 9
]

threshold = training["demand_mw"].quantile(0.95)

# Simulation assumption
capacity_mw = 100

# Identify actual high-demand periods
forecast["actual_high_demand"] = (
    forecast["demand_mw"] >= threshold
)

results = []

models = {
    "Random Forest": "rf_forecast_mw",
    "Published Forecast": "forecast_mw"
}

for model_name, column in models.items():

    # Forecast-based dispatch decision
    dispatch = forecast[column] >= threshold

    actual_high = forecast["actual_high_demand"]

    true_positive = (dispatch & actual_high).sum()
    false_positive = (dispatch & ~actual_high).sum()
    false_negative = (~dispatch & actual_high).sum()

    dispatch_hours = dispatch.sum()

    # Hypothetical hourly demand reduction
    reduction = dispatch.astype(int) * capacity_mw

    adjusted_demand = (
        forecast["demand_mw"] - reduction
    )

    precision = (
        true_positive / dispatch_hours
        if dispatch_hours else 0
    )

    recall = (
        true_positive / actual_high.sum()
        if actual_high.sum() else 0
    )

    results.append({
        "model": model_name,
        "dispatch_hours": dispatch_hours,
        "correct_dispatches": true_positive,
        "false_alarms": false_positive,
        "missed_high_demand_hours": false_negative,
        "precision_pct": precision * 100,
        "recall_pct": recall * 100,
        "simulated_reduction_mwh": reduction.sum(),
        "original_peak_mw": forecast["demand_mw"].max(),
        "adjusted_peak_mw": adjusted_demand.max(),
        "peak_reduction_mw": (
            forecast["demand_mw"].max()
            - adjusted_demand.max()
        )
    })

    forecast[f"{column}_dispatch"] = dispatch
    forecast[f"{column}_adjusted_demand"] = adjusted_demand

summary = pd.DataFrame(results)

print("=" * 60)
print("PJM DEMAND RESPONSE SIMULATION")
print("=" * 60)

print(f"High-demand threshold: {threshold:,.2f} MW")
print(f"Flexible load capacity: {capacity_mw} MW")

print("\nSIMULATION RESULTS")
print(summary.round(2).T.to_string())

summary.to_csv(
    REPORT_DIR / "demand_response_summary.csv",
    index=False
)

forecast.to_csv(
    DATA_DIR / "demand_response_results.csv",
    index=False
)

print("\nDEMAND RESPONSE SIMULATION COMPLETED")