
import pandas as pd
import numpy as np
import joblib
import shap
import lime
import lime.lime_tabular
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from pathlib import Path
from sklearn.model_selection import train_test_split

# ==========================================
# PROJECT PATHS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = BASE_DIR / "data" / "model_ready_dataset.csv"
MODEL_PATH = BASE_DIR / "models" / "best_classification_model.pkl"

OUTPUT_DIR = BASE_DIR / "outputs"
CHART_DIR = OUTPUT_DIR / "charts"

CHART_DIR.mkdir(parents=True, exist_ok=True)

print("\n========== DAY 8: MODEL EXPLAINABILITY ==========\n")

# ==========================================
# 1. LOAD DATASET
# ==========================================

df = pd.read_csv(DATA_PATH)

median_demand = df["Demand"].median()

df["DemandCategory"] = (
    df["Demand"] >= median_demand
).astype(int)

X = df.drop(columns=["Demand", "DemandCategory"])
y = df["DemandCategory"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("Dataset loaded successfully.")

# ==========================================
# 2. LOAD TRAINED MODEL
# ==========================================

pipeline = joblib.load(MODEL_PATH)

preprocessor = pipeline.named_steps["preprocessor"]
classifier = pipeline.named_steps["model"]

print("LightGBM model loaded successfully.")

# ==========================================
# 3. TRANSFORM DATA
# ==========================================

X_train_transformed = preprocessor.transform(X_train)
X_test_transformed = preprocessor.transform(X_test)

feature_names = preprocessor.get_feature_names_out()

# Convert sparse matrices into dense arrays
if hasattr(X_train_transformed, "toarray"):
    X_train_transformed = X_train_transformed.toarray()

if hasattr(X_test_transformed, "toarray"):
    X_test_transformed = X_test_transformed.toarray()

print("Features transformed successfully.")
print("Number of model features:", len(feature_names))

# ==========================================
# 4. SHAP EXPLAINABILITY
# ==========================================

print("\n========== SHAP ANALYSIS ==========")

# Select a small random sample
rng = np.random.default_rng(42)

sample_size = min(200, len(X_test_transformed))

sample_indices = rng.choice(
    len(X_test_transformed),
    size=sample_size,
    replace=False
)

X_shap = X_test_transformed[sample_indices]

# Create SHAP TreeExplainer
explainer = shap.TreeExplainer(classifier)

shap_values = explainer.shap_values(X_shap)

# Handle different SHAP output formats
if isinstance(shap_values, list):
    shap_values_positive = shap_values[1]

elif isinstance(shap_values, np.ndarray) and shap_values.ndim == 3:
    shap_values_positive = shap_values[:, :, 1]

else:
    shap_values_positive = shap_values

# SHAP summary plot
plt.figure(figsize=(10, 7))

shap.summary_plot(
    shap_values_positive,
    X_shap,
    feature_names=feature_names,
    show=False
)

plt.title("SHAP Summary Plot - High Demand")
plt.tight_layout()

plt.savefig(
    CHART_DIR / "shap_summary.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print("SHAP summary plot saved.")

# SHAP feature importance bar plot
plt.figure(figsize=(10, 7))

shap.summary_plot(
    shap_values_positive,
    X_shap,
    feature_names=feature_names,
    plot_type="bar",
    show=False
)

plt.title("SHAP Feature Importance")
plt.tight_layout()

plt.savefig(
    CHART_DIR / "shap_feature_importance.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print("SHAP feature importance plot saved.")

# ==========================================
# 5. LIME EXPLAINABILITY
# ==========================================

print("\n========== LIME ANALYSIS ==========")

# Use a random sample of training data for LIME
lime_train_size = min(5000, len(X_train_transformed))

lime_indices = rng.choice(
    len(X_train_transformed),
    size=lime_train_size,
    replace=False
)

lime_training_data = X_train_transformed[lime_indices]

lime_explainer = lime.lime_tabular.LimeTabularExplainer(
    training_data=lime_training_data,
    feature_names=list(feature_names),
    class_names=["Normal Demand", "High Demand"],
    mode="classification",
    discretize_continuous=True,
    random_state=42
)

# Explain one test record
record_index = 0

record = X_test_transformed[record_index]

lime_explanation = lime_explainer.explain_instance(
    data_row=record,
    predict_fn=classifier.predict_proba,
    num_features=10,
    top_labels=1
)

# Save LIME explanation as HTML
lime_explanation.save_to_file(
    str(OUTPUT_DIR / "lime_explanation.html")
)

# Save LIME chart
fig = lime_explanation.as_pyplot_figure(label=1)

fig.suptitle("LIME Explanation - High Demand")
fig.tight_layout()

fig.savefig(
    CHART_DIR / "lime_explanation.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)

print("LIME explanation saved.")

# Display explained prediction
predicted_class = classifier.predict(
    record.reshape(1, -1)
)[0]

predicted_probability = classifier.predict_proba(
    record.reshape(1, -1)
)[0]

print("\nExplained Test Record:")
print(
    "Prediction:",
    "High Demand" if predicted_class == 1 else "Normal Demand"
)

print("Normal Demand Probability:", round(predicted_probability[0], 4))
print("High Demand Probability:", round(predicted_probability[1], 4))

print("\nLIME Explanation Details:")

for feature, contribution in lime_explanation.as_list(label=1):
    print(feature, ":", round(contribution, 4))

# ==========================================
# 6. COMPLETION
# ==========================================

print("\n========== DAY 8 COMPLETED ==========")

print("\nGenerated files:")
print("1. outputs/charts/shap_summary.png")
print("2. outputs/charts/shap_feature_importance.png")
print("3. outputs/charts/lime_explanation.png")
print("4. outputs/lime_explanation.html")
