
import pandas as pd
import os

print("\n========== FEATURE ENGINEERING ==========")

# 1. Load cleaned dataset
df = pd.read_csv("data/cleaned_charging_records.csv")

print("\nOriginal shape:", df.shape)

# 2. Convert datetime
df["StartDatetime"] = pd.to_datetime(df["StartDatetime"])

# 3. Create time-based features
df["Hour"] = df["StartDatetime"].dt.hour
df["Day"] = df["StartDatetime"].dt.day
df["Month"] = df["StartDatetime"].dt.month
df["DayOfWeek"] = df["StartDatetime"].dt.dayofweek

df["IsWeekend"] = (
    df["DayOfWeek"] >= 5
).astype(int)

# 4. Create time-of-day categories
def get_time_period(hour):
    if 5 <= hour < 12:
        return "Morning"
    elif 12 <= hour < 17:
        return "Afternoon"
    elif 17 <= hour < 21:
        return "Evening"
    else:
        return "Night"

df["TimePeriod"] = df["Hour"].apply(get_time_period)

# 5. Select useful prediction features
# Do not use EndDatetime or Duration because they
# are not known when predicting demand at session start.

features = [
    "ChargerCompany",
    "Location",
    "ChargerType",
    "Month",
    "Day",
    "Hour",
    "DayOfWeek",
    "IsWeekend",
    "TimePeriod"
]

target = "Demand"

model_df = df[features + [target]].copy()

# 6. Treat category columns as categorical data
categorical_columns = [
    "ChargerCompany",
    "Location",
    "ChargerType",
    "TimePeriod"
]

for col in categorical_columns:
    model_df[col] = model_df[col].astype(str)

# 7. Check final dataset
print("\nSelected Features:")
print(features)

print("\nTarget Variable:", target)

print("\nFinal Dataset Shape:", model_df.shape)

print("\nMissing Values:")
print(model_df.isnull().sum())

print("\nSample Records:")
print(model_df.head())

# 8. Save feature-engineered dataset
os.makedirs("data", exist_ok=True)

model_df.to_csv(
    "data/model_ready_dataset.csv",
    index=False
)

print("\nSaved: data/model_ready_dataset.csv")
print("\nFEATURE ENGINEERING COMPLETED!")
print("======================================")
