
import pandas as pd
import numpy as np
import os
import joblib

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline

from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor

from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from xgboost import XGBRegressor
from lightgbm import LGBMRegressor

print("\n========== REGRESSION MODEL TRAINING ==========")

# 1. Load model-ready dataset
df = pd.read_csv("data/model_ready_dataset.csv")

# 2. Separate input features and target
X = df.drop("Demand", axis=1)
y = df["Demand"]

# 3. Identify categorical and numerical features
categorical_features = [
    "ChargerCompany",
    "Location",
    "ChargerType",
    "TimePeriod"
]

numerical_features = [
    "Month",
    "Day",
    "Hour",
    "DayOfWeek",
    "IsWeekend"
]

# 4. Encode categorical features
preprocessor = ColumnTransformer(
    transformers=[
        (
            "categorical",
            OneHotEncoder(handle_unknown="ignore"),
            categorical_features
        ),
        (
            "numerical",
            "passthrough",
            numerical_features
        )
    ]
)

# 5. Split dataset into training and testing
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

print("\nTraining records:", len(X_train))
print("Testing records:", len(X_test))

# 6. Define regression models
models = {
    "Linear Regression": LinearRegression(),

    "Decision Tree": DecisionTreeRegressor(
        max_depth=15,
        random_state=42
    ),

    "Random Forest": RandomForestRegressor(
        n_estimators=100,
        max_depth=20,
        random_state=42,
        n_jobs=-1
    ),

    "Gradient Boosting": GradientBoostingRegressor(
        n_estimators=100,
        learning_rate=0.1,
        max_depth=3,
        random_state=42
    ),

    "XGBoost": XGBRegressor(
        n_estimators=150,
        learning_rate=0.1,
        max_depth=6,
        random_state=42,
        n_jobs=-1,
        objective="reg:squarederror"
    ),

    "LightGBM": LGBMRegressor(
        n_estimators=150,
        learning_rate=0.1,
        max_depth=10,
        random_state=42,
        n_jobs=-1,
        verbosity=-1
    )
}

# 7. Train and evaluate models
results = []
trained_pipelines = {}

for name, model in models.items():

    print(f"\nTraining {name}...")

    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("model", model)
        ]
    )

    pipeline.fit(X_train, y_train)

    predictions = pipeline.predict(X_test)

    mae = mean_absolute_error(y_test, predictions)
    mse = mean_squared_error(y_test, predictions)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_test, predictions)

    results.append({
        "Model": name,
        "MAE": mae,
        "MSE": mse,
        "RMSE": rmse,
        "R2 Score": r2
    })

    trained_pipelines[name] = pipeline

    print("MAE:", round(mae, 4))
    print("MSE:", round(mse, 4))
    print("RMSE:", round(rmse, 4))
    print("R2 Score:", round(r2, 4))

# 8. Compare all models
results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    by="RMSE",
    ascending=True
)

print("\n========== MODEL COMPARISON ==========")
print(results_df.to_string(index=False))

# 9. Identify best model
best_model_name = results_df.iloc[0]["Model"]
best_model = trained_pipelines[best_model_name]

print("\nBest Model:", best_model_name)

# 10. Save results and best model
os.makedirs("models", exist_ok=True)
os.makedirs("outputs", exist_ok=True)

results_df.to_csv(
    "outputs/regression_model_comparison.csv",
    index=False
)

joblib.dump(
    best_model,
    "models/best_regression_model.pkl"
)

print("\nModel comparison saved:")
print("outputs/regression_model_comparison.csv")

print("\nBest model saved:")
print("models/best_regression_model.pkl")

print("\n========== REGRESSION COMPLETED ==========")
