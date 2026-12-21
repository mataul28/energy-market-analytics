from pathlib import Path
import pandas as pd

# Define project directory
BASE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = BASE_DIR / "data" / "raw"

# Locate EIA datasets
files = sorted(DATA_DIR.glob("EIA930_BALANCE_2025*.csv"))

print("=" * 60)
print("ENERGY MARKET ANALYTICS")
print("EIA-930 DATA UNDERSTANDING")
print("=" * 60)

if len(files) != 2:
    raise ValueError(f"Expected 2 CSV files, found {len(files)}")

datasets = []

for file in files:
    df = pd.read_csv(file, low_memory=False)
    datasets.append(df)

    print(f"\nDataset: {file.name}")
    print(f"Rows: {len(df):,}")
    print(f"Columns: {len(df.columns)}")

# Combine both datasets
energy = pd.concat(datasets, ignore_index=True)

print("\nCOMBINED DATASET")
print("=" * 60)

print(f"Total rows: {len(energy):,}")
print(f"Total columns: {len(energy.columns)}")

print("\nCOLUMN NAMES")
for i, column in enumerate(energy.columns, start=1):
    print(f"{i}. {column}")

print("\nDATA TYPES")
print(energy.dtypes)

print("\nFIRST FIVE ROWS")
print(energy.head().to_string())

print("\nDATA UNDERSTANDING COMPLETED")