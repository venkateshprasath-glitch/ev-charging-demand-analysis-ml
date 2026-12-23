
import pandas as pd

# Load dataset
df = pd.read_csv("data/ChargingRecords.csv")

# Convert datetime columns
df["StartDatetime"] = pd.to_datetime(
    df["StartDatetime"], errors="coerce"
)

df["EndDatetime"] = pd.to_datetime(
    df["EndDatetime"], errors="coerce"
)

print("\n========== DATA QUALITY CHECK ==========")

# 1. Display negative duration records
negative_rows = df[df["Duration"] < 0]

print("\nNegative Duration Records:")
print(negative_rows[
    ["StartDatetime", "EndDatetime", "Duration", "Demand"]
].to_string(index=False))

# 2. Compare recorded duration with datetime difference
df["CalculatedDuration"] = (
    df["EndDatetime"] - df["StartDatetime"]
).dt.total_seconds() / 60

print("\nDuration Comparison:")
print(
    df.loc[df["Duration"] < 0, [
        "Duration", "CalculatedDuration"
    ]].to_string(index=False)
)

# 3. Check invalid datetime values
print("\nInvalid StartDatetime:", df["StartDatetime"].isna().sum())
print("Invalid EndDatetime:", df["EndDatetime"].isna().sum())

print("\n========================================")
