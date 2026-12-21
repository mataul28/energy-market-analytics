from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

BASE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = BASE_DIR / "data" / "processed"
REPORT_DIR = BASE_DIR / "reports"

FIGURE_DIR = REPORT_DIR / "figures"
FIGURE_DIR.mkdir(parents=True, exist_ok=True)

# Load processed dataset
df = pd.read_csv(DATA_DIR / "pjm_energy_2025_clean.csv")

df["timestamp_local"] = pd.to_datetime(
    df["timestamp_local"], utc=True
).dt.tz_convert("America/New_York")

df = df.sort_values("timestamp_local")

# Convert MW to GW
df["demand_gw"] = df["demand_mw"] / 1000

sns.set_theme(style="whitegrid")

# ==========================================
# 1. DAILY ELECTRICITY DEMAND
# ==========================================

daily = df.groupby(
    df["timestamp_local"].dt.date
)["demand_gw"].agg(["mean", "max", "count", "size"])

# Exclude incomplete days from daily charts
complete = daily["count"] == daily["size"]

daily.loc[~complete, ["mean", "max"]] = float("nan")
daily.index = pd.to_datetime(daily.index)

plt.figure(figsize=(15, 6))

plt.plot(
    daily.index,
    daily["mean"],
    color="#2563EB",
    label="Average Demand"
)

plt.plot(
    daily.index,
    daily["max"],
    color="#F59E0B",
    alpha=0.8,
    label="Peak Demand"
)

plt.title("PJM Daily Electricity Demand - 2025")
plt.xlabel("Date")
plt.ylabel("Electricity Demand (GW)")
plt.legend()
plt.tight_layout()

plt.savefig(
    FIGURE_DIR / "01_daily_demand.png",
    dpi=300
)

plt.close()

# ==========================================
# 2. MONTHLY PEAK DEMAND
# ==========================================

monthly = df.groupby("month")["demand_gw"].agg(
    ["mean", "max", "min", "count", "size"]
)

monthly["completeness_pct"] = (
    monthly["count"] / monthly["size"] * 100
)

months = [
    "Jan", "Feb", "Mar", "Apr", "May", "Jun",
    "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"
]

plt.figure(figsize=(12, 6))

ax = sns.barplot(
    x=[months[m - 1] for m in monthly.index],
    y=monthly["max"].values,
    color="#2563EB"
)

ax.bar_label(ax.containers[0], fmt="%.1f")

plt.title("PJM Monthly Peak Electricity Demand - 2025")
plt.xlabel("Month")
plt.ylabel("Observed Peak Demand (GW)")
plt.tight_layout()

plt.savefig(
    FIGURE_DIR / "02_monthly_peak_demand.png",
    dpi=300
)

plt.close()

# ==========================================
# 3. HOURLY DEMAND PROFILE
# ==========================================

df["day_type"] = df["is_weekend"].map({
    True: "Weekend",
    False: "Weekday"
})

hourly = df.groupby(
    ["hour", "day_type"]
)["demand_gw"].mean().reset_index()

plt.figure(figsize=(12, 6))

sns.lineplot(
    data=hourly,
    x="hour",
    y="demand_gw",
    hue="day_type",
    marker="o",
    palette=["#2563EB", "#F59E0B"]
)

plt.title("PJM Hourly Demand: Weekday vs Weekend")
plt.xlabel("Hour of Day (Eastern Time)")
plt.ylabel("Average Demand (GW)")
plt.xticks(range(24))
plt.tight_layout()

plt.savefig(
    FIGURE_DIR / "03_hourly_demand_profile.png",
    dpi=300
)

plt.close()

# Export analytical summaries
monthly.to_csv(REPORT_DIR / "monthly_demand_summary.csv")

hourly.to_csv(
    REPORT_DIR / "hourly_demand_summary.csv",
    index=False
)

# Identify highest observed demand
peak = df.loc[df["demand_mw"].idxmax()]

print("=" * 60)
print("PJM EXPLORATORY DATA ANALYSIS")
print("=" * 60)

print("\nMONTHLY DEMAND STATISTICS (GW)")
print(monthly.round(2).to_string())

print("\nANNUAL PEAK DEMAND")
print(f"Date and time: {peak['timestamp_local']}")
print(f"Peak demand: {peak['demand_gw']:.2f} GW")

print("\nINCOMPLETE DAYS")
print((~complete).sum())

print("\nCharts successfully saved to reports/figures")
print("EDA COMPLETED")