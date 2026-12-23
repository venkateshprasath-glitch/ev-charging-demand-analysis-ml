
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

# Load cleaned dataset
df = pd.read_csv("data/cleaned_charging_records.csv")

# Create output folder
os.makedirs("outputs/charts", exist_ok=True)

# Plot style
sns.set_theme(style="whitegrid")

print("\n========== EDA ANALYSIS ==========")

# 1. Demand by Location
plt.figure(figsize=(12, 6))

location_demand = df.groupby("Location")["Demand"].mean().sort_values(ascending=False)

sns.barplot(x=location_demand.index, y=location_demand.values)

plt.title("Average Charging Demand by Location")
plt.xlabel("Location")
plt.ylabel("Average Demand")
plt.xticks(rotation=45)
plt.tight_layout()

plt.savefig("outputs/charts/demand_by_location.png")
plt.close()

print("\n1. Average Demand by Location:")
print(location_demand)

# 2. Charging Count by Charger Type
plt.figure(figsize=(8, 5))

sns.countplot(data=df, x="ChargerType")

plt.title("Charging Sessions by Charger Type")
plt.xlabel("Charger Type")
plt.ylabel("Number of Sessions")
plt.tight_layout()

plt.savefig("outputs/charts/charger_type_usage.png")
plt.close()

print("\n2. Charger Type Counts:")
print(df["ChargerType"].value_counts())

# 3. Demand by Hour
plt.figure(figsize=(12, 6))

hourly_demand = df.groupby("Hour")["Demand"].mean()

sns.lineplot(x=hourly_demand.index, y=hourly_demand.values, marker="o")

plt.title("Average Charging Demand by Hour")
plt.xlabel("Hour of Day")
plt.ylabel("Average Demand")
plt.xticks(range(0, 24))
plt.tight_layout()

plt.savefig("outputs/charts/demand_by_hour.png")
plt.close()

print("\n3. Average Demand by Hour:")
print(hourly_demand)

# 4. Demand by Month
plt.figure(figsize=(10, 5))

monthly_demand = df.groupby("Month")["Demand"].mean()

sns.barplot(x=monthly_demand.index, y=monthly_demand.values)

plt.title("Average Charging Demand by Month")
plt.xlabel("Month")
plt.ylabel("Average Demand")
plt.tight_layout()

plt.savefig("outputs/charts/demand_by_month.png")
plt.close()

print("\n4. Average Demand by Month:")
print(monthly_demand)

# 5. Weekday vs Weekend
plt.figure(figsize=(8, 5))

weekend_demand = df.groupby("IsWeekend")["Demand"].mean()

sns.barplot(x=weekend_demand.index, y=weekend_demand.values)

plt.title("Weekday vs Weekend Charging Demand")
plt.xlabel("0 = Weekday, 1 = Weekend")
plt.ylabel("Average Demand")
plt.tight_layout()

plt.savefig("outputs/charts/weekday_weekend_demand.png")
plt.close()

print("\n5. Weekday vs Weekend Demand:")
print(weekend_demand)

# 6. Duration vs Demand
plt.figure(figsize=(10, 6))

sns.scatterplot(
    data=df.sample(min(3000, len(df)), random_state=42),
    x="Duration",
    y="Demand",
    alpha=0.5
)

plt.title("Charging Duration vs Demand")
plt.xlabel("Duration (Minutes)")
plt.ylabel("Demand")
plt.tight_layout()

plt.savefig("outputs/charts/duration_vs_demand.png")
plt.close()

# 7. Demand Distribution
plt.figure(figsize=(10, 5))

sns.histplot(df["Demand"], bins=40, kde=True)

plt.title("Distribution of Charging Demand")
plt.xlabel("Demand")
plt.ylabel("Frequency")
plt.tight_layout()

plt.savefig("outputs/charts/demand_distribution.png")
plt.close()

print("\n7. Demand Statistics:")
print(df["Demand"].describe())

print("\n=================================")
print("EDA ANALYSIS COMPLETED!")
print("All charts saved in outputs/charts/")
