from pathlib import Path
import pandas as pd

BASE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = BASE_DIR / "data" / "raw"
REPORT_DIR = BASE_DIR / "reports"

REPORT_DIR.mkdir(exist_ok=True)

# Load historical electricity data
files = sorted(DATA_DIR.glob("EIA930_BALANCE_2025*.csv"))

energy = pd.concat(
    [pd.read_csv(file, low_memory=False) for file in files],
    ignore_index=True
)

# Filter PJM balancing authority
pjm = energy[
    energy["Balancing Authority"].str.strip() == "PJM"
].copy()

if pjm.empty:
    raise ValueError("No PJM records found.")

# Convert UTC timestamps
pjm["timestamp_utc"] = pd.to_datetime(
    pjm["UTC Time at End of Hour"],
    format="%m/%d/%Y %I:%M:%S %p",
    errors="coerce",
    utc=True
)

pjm = pjm.sort_values("timestamp_utc")

print("=" * 60)
print("PJM ENERGY MARKET - DATASET PROFILING")
print("=" * 60)

print(f"\nTotal US records: {len(energy):,}")
print(f"Total PJM records: {len(pjm):,}")
print(f"Total columns: {len(pjm.columns)}")

print("\nTIME COVERAGE")
print("Start:", pjm["timestamp_utc"].min())
print("End:", pjm["timestamp_utc"].max())

print("\nINVALID TIMESTAMPS")
print(pjm["timestamp_utc"].isna().sum())

print("\nDUPLICATE TIMESTAMPS")
print(pjm["timestamp_utc"].dropna().duplicated().sum())

# Missing value analysis
profile = pd.DataFrame({
    "data_type": pjm.dtypes.astype(str),
    "missing_values": pjm.isna().sum(),
    "missing_percentage": (
        pjm.isna().mean() * 100
    ).round(2)
})

print("\nDATA QUALITY PROFILE")
print(profile.to_string())

# Descriptive statistics
columns = [
    "Demand Forecast (MW)",
    "Demand (MW)",
    "Net Generation (MW)",
    "Total Interchange (MW)"
]

print("\nDESCRIPTIVE STATISTICS")
print(pjm[columns].describe().round(2).to_string())

# Save profiling report
profile.to_csv(REPORT_DIR / "pjm_dataset_profile.csv")

print("\nDATASET PROFILING COMPLETED")