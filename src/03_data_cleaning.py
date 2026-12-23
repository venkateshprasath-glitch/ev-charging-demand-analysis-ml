
import pandas as pd
import os

print("\n========== DATA CLEANING STARTED ==========")

# 1. Load original dataset
df = pd.read_csv("data/ChargingRecords.csv")

print("\nOriginal dataset shape:", df.shape)

# 2. Remove duplicate records
duplicates = df.duplicated().sum()

df = df.drop_duplicates()

print("\nDuplicate records removed:", duplicates)

# 3. Convert datetime columns
df["StartDatetime"] = pd.to_datetime(
    df["StartDatetime"], errors="coerce"
)

df["EndDatetime"] = pd.to_datetime(
    df["EndDatetime"], errors="coerce"
)

# 4. Remove records with invalid datetime values
invalid_dates = df[
    df["StartDatetime"].isna() |
    df["EndDatetime"].isna()
].shape[0]

df = df.dropna(
    subset=["StartDatetime", "EndDatetime"]
)

print("Invalid datetime records removed:", invalid_dates)

# 5. Remove negative duration records
negative_duration = (df["Duration"] < 0).sum()

df = df[df["Duration"] >= 0].copy()

print("Negative duration records removed:", negative_duration)

# 6. Check remaining missing values
print("\nMissing values after cleaning:")
print(df.isnull().sum())

# 7. Create useful date and time features
df["Year"] = df["StartDatetime"].dt.year
df["Month"] = df["StartDatetime"].dt.month
df["Day"] = df["StartDatetime"].dt.day
df["Hour"] = df["StartDatetime"].dt.hour
df["DayOfWeek"] = df["StartDatetime"].dt.dayofweek

df["IsWeekend"] = (
    df["DayOfWeek"] >= 5
).astype(int)

# 8. Save cleaned dataset
os.makedirs("data", exist_ok=True)
os.makedirs("outputs", exist_ok=True)

df.to_csv(
    "data/cleaned_charging_records.csv",
    index=False
)

# 9. Save cleaning report
report = {
    "Original Records": [72856],
    "Duplicates Removed": [duplicates],
    "Invalid Datetimes Removed": [invalid_dates],
    "Negative Durations Removed": [negative_duration],
    "Final Records": [len(df)]
}

report_df = pd.DataFrame(report)

report_df.to_csv(
    "outputs/data_cleaning_report.csv",
    index=False
)

# 10. Display final results
print("\n========== CLEANING SUMMARY ==========")

print("Final dataset shape:", df.shape)

print("\nFinal columns:")
print(df.columns.tolist())

print("\nDuration statistics:")
print(df["Duration"].describe())

print("\nDemand statistics:")
print(df["Demand"].describe())

print("\nCleaned dataset saved successfully!")
print("File: data/cleaned_charging_records.csv")

print("\n======================================")
