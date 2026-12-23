
import pandas as pd
import os

# Load dataset
DATA_PATH = "data/ChargingRecords.csv"
df = pd.read_csv(DATA_PATH)

# Clean column names
df.columns = df.columns.str.strip()

print("\n========== DATASET INSPECTION ==========")

# 1. Dataset shape
print("\nDataset Shape:", df.shape)

# 2. First five records
print("\nFirst 5 Records:")
print(df.head())

# 3. Column information
print("\nColumn Names:")
print(df.columns.tolist())

# 4. Data types
print("\nData Types:")
print(df.dtypes)

# 5. Missing values
print("\nMissing Values:")
print(df.isnull().sum())

# 6. Duplicate records
print("\nDuplicate Records:")
print(df.duplicated().sum())

# 7. Statistical summary
print("\nStatistical Summary:")
print(df.describe(include="all").T)

# 8. Duration analysis
print("\nDuration Information:")
print(df["Duration"].describe())

# 9. Demand analysis
print("\nDemand Information:")
print(df["Demand"].describe())

# 10. Date information
print("\nDatetime Information:")
for col in ["StartDatetime", "EndDatetime"]:
    print(f"\n{col}:")
    print("Data type:", df[col].dtype)
    print("Sample:", df[col].head(3).tolist())

# 11. Check negative durations
print("\nNegative Duration Records:")
print((df["Duration"] < 0).sum())

# 12. Save reports
os.makedirs("outputs", exist_ok=True)

df.isnull().sum().to_csv(
    "outputs/missing_values_report.csv"
)

df.describe(include="all").T.to_csv(
    "outputs/dataset_summary.csv"
)

print("\n========================================")
print("DATASET INSPECTION COMPLETED!")
print("Reports saved in outputs folder.")
