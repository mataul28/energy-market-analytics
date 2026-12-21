from pathlib import Path
import pandas as pd

BASE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = BASE_DIR / "data" / "raw"
OUTPUT_DIR = BASE_DIR / "data" / "processed"
REPORT_DIR = BASE_DIR / "reports"

OUTPUT_DIR.mkdir(exist_ok=True)
REPORT_DIR.mkdir(exist_ok=True)

# Load datasets
files = sorted(DATA_DIR.glob("EIA930_BALANCE_2025*.csv"))

energy = pd.concat(
    [pd.read_csv(file, low_memory=False) for file in files],
    ignore_index=True
)

# Filter PJM records
pjm = energy[
    energy["Balancing Authority"].str.strip() == "PJM"
].copy()

# Select relevant variables
columns = {
    "UTC Time at End of Hour": "timestamp_utc",
    "Balancing Authority": "balancing_authority",
    "Demand Forecast (MW)": "forecast_mw",
    "Demand (MW)": "demand_mw",
    "Net Generation (MW)": "generation_mw",
    "Total Interchange (MW)": "interchange_mw"
}

pjm = pjm[list(columns)].rename(columns=columns)

# Convert timestamps
pjm["timestamp_utc"] = pd.to_datetime(
    pjm["timestamp_utc"],
    format="%m/%d/%Y %I:%M:%S %p",
    errors="coerce",
    utc=True
)

# Validate timestamp integrity
if pjm["timestamp_utc"].isna().any():
    raise ValueError("Invalid timestamps detected.")

if pjm["timestamp_utc"].duplicated().any():
    raise ValueError("Duplicate timestamps detected.")

pjm = pjm.sort_values("timestamp_utc").reset_index(drop=True)

# Check hourly continuity
expected_hours = pd.date_range(
    start=pjm["timestamp_utc"].min(),
    end=pjm["timestamp_utc"].max(),
    freq="h"
)

missing_hours = expected_hours.difference(
    pjm["timestamp_utc"]
)

# Identify missing observations
metrics = [
    "forecast_mw",
    "demand_mw",
    "generation_mw",
    "interchange_mw"
]

pjm["has_missing_data"] = pjm[metrics].isna().any(axis=1)

missing_records = pjm[pjm["has_missing_data"]]

# Feature engineering
pjm["interval_start_utc"] = (
    pjm["timestamp_utc"] - pd.Timedelta(hours=1)
)

pjm["timestamp_local"] = (
    pjm["interval_start_utc"]
    .dt.tz_convert("America/New_York")
)

pjm["year"] = pjm["timestamp_local"].dt.year
pjm["month"] = pjm["timestamp_local"].dt.month
pjm["hour"] = pjm["timestamp_local"].dt.hour
pjm["day_of_week"] = pjm["timestamp_local"].dt.day_name()

pjm["is_weekend"] = (
    pjm["timestamp_local"].dt.dayofweek >= 5
)

# Export reports and processed data
missing_records.to_csv(
    REPORT_DIR / "pjm_missing_records.csv",
    index=False
)

pjm.to_csv(
    OUTPUT_DIR / "pjm_energy_2025_clean.csv",
    index=False
)

print("=" * 60)
print("PJM ENERGY MARKET - DATA CLEANING")
print("=" * 60)

print(f"Total records: {len(pjm):,}")
print(f"Missing hourly timestamps: {len(missing_hours)}")
print(f"Records with missing data: {len(missing_records)}")

print("\nMISSING VALUES BY VARIABLE")
print(pjm[metrics].isna().sum())

print("\nMISSING RECORDS")
print(missing_records.to_string(index=False))

print("\nDATA CLEANING COMPLETED")