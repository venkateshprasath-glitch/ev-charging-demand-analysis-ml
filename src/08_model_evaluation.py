
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    roc_curve
)

# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = BASE_DIR / "data" / "model_ready_dataset.csv"
MODEL_PATH = BASE_DIR / "models" / "best_classification_model.pkl"
OUTPUT_DIR = BASE_DIR / "outputs"
CHART_DIR = OUTPUT_DIR / "charts"

CHART_DIR.mkdir(parents=True, exist_ok=True)

print("\n========== DAY 7: MODEL EVALUATION ==========\n")

# 1. Load dataset
df = pd.read_csv(DATA_PATH)

print("Dataset shape:", df.shape)

# 2. Create classification target
median_demand = df["Demand"].median()

df["DemandCategory"] = (
    df["Demand"] >= median_demand
).astype(int)

print("Median Demand:", median_demand)

# 3. Select features and target
X = df.drop(columns=["Demand", "DemandCategory"])
y = df["DemandCategory"]

# 4. Recreate the same train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# 5. Load trained best model
model = joblib.load(MODEL_PATH)

print("\nBest model loaded: LightGBM")

# 6. Make predictions
y_pred = model.predict(X_test)
y_prob = model.predict_proba(X_test)[:, 1]

# 7. Evaluation metrics
print("\n========== CLASSIFICATION RESULTS ==========")

print("Accuracy:", round(accuracy_score(y_test, y_pred), 4))
print("Precision:", round(precision_score(y_test, y_pred), 4))
print("Recall:", round(recall_score(y_test, y_pred), 4))
print("F1 Score:", round(f1_score(y_test, y_pred), 4))
print("ROC-AUC:", round(roc_auc_score(y_test, y_prob), 4))

print("\nClassification Report:")
print(
    classification_report(
        y_test,
        y_pred,
        target_names=["Normal Demand", "High Demand"]
    )
)

# 8. Confusion Matrix
cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(7, 5))
sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["Normal", "High"],
    yticklabels=["Normal", "High"]
)

plt.title("LightGBM Confusion Matrix")
plt.xlabel("Predicted Demand")
plt.ylabel("Actual Demand")
plt.tight_layout()

plt.savefig(
    CHART_DIR / "confusion_matrix.png",
    dpi=300
)
plt.close()

print("\nConfusion matrix saved.")

# 9. ROC Curve
fpr, tpr, thresholds = roc_curve(y_test, y_prob)
roc_auc = roc_auc_score(y_test, y_prob)

plt.figure(figsize=(7, 5))
plt.plot(
    fpr,
    tpr,
    label=f"LightGBM (AUC = {roc_auc:.3f})"
)
plt.plot(
    [0, 1],
    [0, 1],
    linestyle="--",
    label="Random Classifier"
)

plt.title("LightGBM ROC Curve")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.legend()
plt.tight_layout()

plt.savefig(
    CHART_DIR / "roc_curve.png",
    dpi=300
)
plt.close()

print("ROC curve saved.")

# 10. Feature Importance
pipeline = model

preprocessor = pipeline.named_steps["preprocessor"]
classifier = pipeline.named_steps["model"]

feature_names = preprocessor.get_feature_names_out()
importance_values = classifier.feature_importances_

importance_df = pd.DataFrame({
    "Feature": feature_names,
    "Importance": importance_values
})

importance_df = importance_df.sort_values(
    by="Importance",
    ascending=False
)

importance_df.to_csv(
    OUTPUT_DIR / "feature_importance.csv",
    index=False
)

# Plot top 15 features
top_features = importance_df.head(15).sort_values(
    by="Importance",
    ascending=True
)

plt.figure(figsize=(10, 7))
plt.barh(
    top_features["Feature"],
    top_features["Importance"]
)

plt.title("Top 15 Important Features - LightGBM")
plt.xlabel("Feature Importance")
plt.ylabel("Features")
plt.tight_layout()

plt.savefig(
    CHART_DIR / "feature_importance.png",
    dpi=300
)
plt.close()

print("Feature importance saved.")

print("\n========== DAY 7 COMPLETED ==========")
print("\nGenerated files:")
print("1. outputs/charts/confusion_matrix.png")
print("2. outputs/charts/roc_curve.png")
print("3. outputs/charts/feature_importance.png")
print("4. outputs/feature_importance.csv")
