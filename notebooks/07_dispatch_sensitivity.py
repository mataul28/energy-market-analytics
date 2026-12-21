from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

BASE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = BASE_DIR / "data" / "processed"
REPORT_DIR = BASE_DIR / "reports"
FIGURE_DIR = REPORT_DIR / "figures"

FIGURE_DIR.mkdir(parents=True, exist_ok=True)

historical = pd.read_csv(
    DATA_DIR / "pjm_energy_2025_clean.csv"
)

df = pd.read_csv(
    DATA_DIR / "pjm_forecast_results.csv"
)

# Fixed high-demand target
threshold = historical.loc[
    historical["month"] <= 9,
    "demand_mw"
].quantile(0.95)

actual_high = df["demand_mw"] >= threshold

# Sensitivity scenarios
margins = [0, 2500, 5000, 7500, 10000]
capacity_mw = 100

models = {
    "Random Forest": "rf_forecast_mw",
    "Published Forecast": "forecast_mw"
}

results = []

for model_name, column in models.items():

    for margin in margins:

        trigger = threshold - margin

        dispatch = df[column] >= trigger

        tp = (dispatch & actual_high).sum()
        fp = (dispatch & ~actual_high).sum()
        fn = (~dispatch & actual_high).sum()

        precision = (
            tp / (tp + fp) * 100
            if tp + fp > 0 else np.nan
        )

        recall = (
            tp / (tp + fn) * 100
            if tp + fn > 0 else np.nan
        )

        reduction = dispatch.astype(int) * capacity_mw

        adjusted = df["demand_mw"] - reduction

        results.append({
            "model": model_name,
            "safety_margin_mw": margin,
            "dispatch_trigger_mw": trigger,
            "dispatch_hours": dispatch.sum(),
            "correct_dispatches": tp,
            "false_alarms": fp,
            "missed_hours": fn,
            "precision_pct": precision,
            "recall_pct": recall,
            "reduction_mwh": reduction.sum(),
            "peak_reduction_mw": (
                df["demand_mw"].max()
                - adjusted.max()
            )
        })

summary = pd.DataFrame(results)

print("=" * 60)
print("DEMAND RESPONSE SENSITIVITY ANALYSIS")
print("=" * 60)

print(summary.round(2).to_string(index=False))

summary.to_csv(
    REPORT_DIR / "dispatch_sensitivity.csv",
    index=False
)

# Visualize recall versus false alarms
plt.figure(figsize=(10, 6))

for name, group in summary.groupby("model"):

    plt.plot(
        group["false_alarms"],
        group["recall_pct"],
        marker="o",
        label=name
    )

    for _, row in group.iterrows():
        plt.annotate(
            f"{row['safety_margin_mw'] / 1000:g} GW",
            (row["false_alarms"], row["recall_pct"]),
            xytext=(5, 5),
            textcoords="offset points",
            fontsize=8
        )

plt.title("Demand Response: Recall vs False Alarms")
plt.xlabel("False Alarm Hours")
plt.ylabel("Recall (%)")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    FIGURE_DIR / "05_dispatch_sensitivity.png",
    dpi=300
)

plt.close()

print("\nSENSITIVITY ANALYSIS COMPLETED")