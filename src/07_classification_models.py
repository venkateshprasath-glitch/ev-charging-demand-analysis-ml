
import pandas as pd
import numpy as np
import os
import joblib

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import LinearSVC

from xgboost import XGBClassifier
from lightgbm import LGBMClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score
)

print("\n========== CLASSIFICATION MODEL TRAINING ==========")

# 1. Load dataset
df = pd.read_csv("data/model_ready_dataset.csv")

# 2. Create classification target using median
median_demand = df["Demand"].median()

df["DemandCategory"] = np.where(
    df["Demand"] >= median_demand,
    1,
    0
)

print("\nMedian Demand:", median_demand)
print("0 = Normal Demand")
print("1 = High Demand")

print("\nClass Distribution:")
print(df["DemandCategory"].value_counts())

# 3. Separate features and target
X = df.drop(
    ["Demand", "DemandCategory"],
    axis=1
)

y = df["DemandCategory"]

# 4. Identify categorical and numerical features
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

# 5. Preprocessing
preprocessor = ColumnTransformer(
    transformers=[
        (
            "categorical",
            OneHotEncoder(handle_unknown="ignore"),
            categorical_features
        ),
        (
            "numerical",
            StandardScaler(),
            numerical_features
        )
    ]
)

# 6. Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTraining records:", len(X_train))
print("Testing records:", len(X_test))

# 7. Define classification models
models = {
    "Logistic Regression": LogisticRegression(
        max_iter=1000,
        class_weight="balanced"
    ),

    "Decision Tree": DecisionTreeClassifier(
        max_depth=15,
        class_weight="balanced",
        random_state=42
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=100,
        max_depth=20,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    ),

    "KNN": KNeighborsClassifier(
        n_neighbors=5,
        n_jobs=-1
    ),

    "SVM": LinearSVC(
        class_weight="balanced",
        max_iter=5000,
        random_state=42
    ),

    "XGBoost": XGBClassifier(
        n_estimators=150,
        learning_rate=0.1,
        max_depth=6,
        random_state=42,
        n_jobs=-1,
        eval_metric="logloss"
    ),

    "LightGBM": LGBMClassifier(
        n_estimators=150,
        learning_rate=0.1,
        max_depth=10,
        random_state=42,
        n_jobs=-1,
        verbosity=-1
    )
}

# 8. Train and evaluate models
results = []
trained_models = {}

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

    # Obtain scores for ROC-AUC
    if hasattr(pipeline, "predict_proba"):
        scores = pipeline.predict_proba(X_test)[:, 1]
    else:
        scores = pipeline.decision_function(X_test)

    accuracy = accuracy_score(y_test, predictions)
    precision = precision_score(
        y_test, predictions, zero_division=0
    )
    recall = recall_score(
        y_test, predictions, zero_division=0
    )
    f1 = f1_score(
        y_test, predictions, zero_division=0
    )
    roc_auc = roc_auc_score(y_test, scores)

    results.append({
        "Model": name,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1 Score": f1,
        "ROC-AUC": roc_auc
    })

    trained_models[name] = pipeline

    print("Accuracy:", round(accuracy, 4))
    print("Precision:", round(precision, 4))
    print("Recall:", round(recall, 4))
    print("F1 Score:", round(f1, 4))
    print("ROC-AUC:", round(roc_auc, 4))

# 9. Compare models
results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    by="F1 Score",
    ascending=False
)

print("\n========== CLASSIFICATION COMPARISON ==========")
print(results_df.to_string(index=False))

# 10. Save best model
best_model_name = results_df.iloc[0]["Model"]
best_model = trained_models[best_model_name]

print("\nBest Model:", best_model_name)

os.makedirs("models", exist_ok=True)
os.makedirs("outputs", exist_ok=True)

results_df.to_csv(
    "outputs/classification_model_comparison.csv",
    index=False
)

joblib.dump(
    best_model,
    "models/best_classification_model.pkl"
)

print("\nResults saved:")
print("outputs/classification_model_comparison.csv")

print("\nBest model saved:")
print("models/best_classification_model.pkl")

print("\n========== CLASSIFICATION COMPLETED ==========")
