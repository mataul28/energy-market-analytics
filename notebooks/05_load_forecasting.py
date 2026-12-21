from pathlib import Path

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error

BASE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = BASE_DIR / "data" / "processed"
REPORT_DIR = BASE_DIR / "reports"
FIGURE_DIR = REPORT_DIR / "figures"

FIGURE_DIR.mkdir(parents=True, exist_ok=True)

# Load processed data
df = pd.read_csv(DATA_DIR / "pjm_energy_2025_clean.csv")

df["interval_start_utc"] = pd.to_datetime(
    df["interval_start_utc"], utc=True
)

df = df.set_index("interval_start_utc").sort_index()
df = df.asfreq("h")

# Calendar features
local_time = df.index.tz_convert("America/New_York")

df["hour"] = local_time.hour
df["month"] = local_time.month
df["day_of_week"] = local_time.dayofweek
df["is_weekend"] = (local_time.dayofweek >= 5).astype(int)

# Historical load features
# Use observations available before the target day
df["lag_48h"] = df["demand_mw"].shift(48)
df["lag_168h"] = df["demand_mw"].shift(168)

df["rolling_mean_24h"] = (
    df["demand_mw"].shift(48).rolling(24).mean()
)

features = [
    "hour",
    "month",
    "day_of_week",
    "is_weekend",
    "lag_48h",
    "lag_168h",
    "rolling_mean_24h"
]

# Chronological train-test split
cutoff = pd.Timestamp(
    "2025-10-01",
    tz="America/New_York"
)

train = df[df.index < cutoff].dropna(
    subset=features + ["demand_mw"]
)

test = df[df.index >= cutoff].dropna(
    subset=features + ["demand_mw", "forecast_mw"]
).copy()

X_train = train[features]
y_train = train["demand_mw"]

X_test = test[features]
y_test = test["demand_mw"]

# Train forecasting model
model = RandomForestRegressor(
    n_estimators=200,
    max_depth=15,
    random_state=42,
    n_jobs=-1
)

model.fit(X_train, y_train)

# Generate predictions
test["rf_forecast_mw"] = model.predict(X_test)
test["naive_forecast_mw"] = test["lag_168h"]

# Evaluation function
def evaluate(name, actual, predicted):
    return {
        "model": name,
        "MAE_MW": mean_absolute_error(actual, predicted),
        "RMSE_MW": np.sqrt(
            mean_squared_error(actual, predicted)
        ),
        "MAPE_pct": np.mean(
            np.abs(
                (actual - predicted) / actual
            )
        ) * 100
    }

results = pd.DataFrame([
    evaluate(
        "Seasonal Naive",
        y_test,
        test["naive_forecast_mw"]
    ),
    evaluate(
        "Random Forest",
        y_test,
        test["rf_forecast_mw"]
    ),
    evaluate(
        "Published Forecast",
        y_test,
        test["forecast_mw"]
    )
])

# Print results
print("=" * 60)
print("PJM ELECTRICITY LOAD FORECASTING")
print("=" * 60)

print(f"Training observations: {len(train):,}")
print(f"Testing observations: {len(test):,}")

print("\nMODEL PERFORMANCE")
print(results.round(2).to_string(index=False))

# Visualize model predictions
sample = test.head(168)

plt.figure(figsize=(16, 6))

plt.plot(
    sample.index.tz_convert("America/New_York"),
    sample["demand_mw"] / 1000,
    label="Actual Demand",
    color="#1E293B",
    linewidth=2
)

plt.plot(
    sample.index.tz_convert("America/New_York"),
    sample["rf_forecast_mw"] / 1000,
    label="Random Forest",
    color="#2563EB",
    linestyle="--"
)

plt.plot(
    sample.index.tz_convert("America/New_York"),
    sample["forecast_mw"] / 1000,
    label="Published Forecast",
    color="#F59E0B",
    alpha=0.8
)

plt.title("PJM Electricity Demand Forecast Comparison")
plt.xlabel("Date and Time (Eastern Time)")
plt.ylabel("Electricity Demand (GW)")
plt.legend()
plt.tight_layout()

plt.savefig(
    FIGURE_DIR / "04_load_forecasting.png",
    dpi=300
)

plt.close()

# Export results
results.to_csv(
    REPORT_DIR / "forecast_model_performance.csv",
    index=False
)

test.to_csv(
    DATA_DIR / "pjm_forecast_results.csv"
)

print("\nLOAD FORECASTING COMPLETED")