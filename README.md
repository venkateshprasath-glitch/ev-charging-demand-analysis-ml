# 🔋 EV Charging Demand Prediction and Usage Pattern Analysis

A Machine Learning project that analyzes Electric Vehicle (EV) charging usage patterns and predicts charging demand using regression and classification algorithms.

## 📌 Project Overview

Electric vehicle adoption is increasing, making charging demand analysis important for understanding charging usage patterns.

This project uses historical EV charging transaction data to:
- Analyze charging demand patterns.
- Predict numerical charging demand.
- Classify charging sessions into Normal Demand and High Demand.
- Compare multiple machine learning algorithms.
- Explain model predictions using SHAP and LIME.
- Visualize results through an interactive Streamlit dashboard.

## 🎯 Objectives

- Perform data cleaning and preprocessing.
- Conduct exploratory data analysis (EDA).
- Engineer useful time-based features.
- Develop regression and classification models.
- Evaluate model performance.
- Understand important prediction features.
- Build an interactive dashboard.

## 📊 Dataset Information

| Description | Value |
|---|---:|
| Original records | 72,856 |
| Cleaned records | 72,826 |
| Original columns | 13 |
| Model-ready columns | 10 |
| Missing values after cleaning | 0 |

The dataset contains EV charging transaction information, including charger company, location, charger type, timestamps, duration and demand.

## 🛠️ Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- XGBoost
- LightGBM
- SHAP
- LIME
- Streamlit
- Plotly
- Joblib

## 🤖 Machine Learning Algorithms

### Regression

1. Linear Regression
2. Decision Tree Regressor
3. Random Forest Regressor
4. Gradient Boosting Regressor
5. XGBoost Regressor
6. LightGBM Regressor

**Best model: LightGBM**

- MAE: 9.33
- RMSE: 12.39
- R²: 0.149

### Classification

1. Logistic Regression
2. Decision Tree
3. Random Forest
4. K-Nearest Neighbors
5. Support Vector Machine
6. XGBoost
7. LightGBM

Demand categories:
- 0 = Normal Demand
- 1 = High Demand

**Best model: LightGBM**

- Accuracy: 66.13%
- Precision: 64.71%
- Recall: 71.06%
- F1 Score: 67.74%
- ROC-AUC: 71.98%

## 📈 Model Explainability

The project uses two explainability techniques:

**SHAP**
- Global feature importance.
- SHAP summary visualization.
- Feature influence on model predictions.

**LIME**
- Explains an individual prediction.
- Identifies features supporting or opposing a prediction.

## 🖥️ Streamlit Dashboard

The dashboard includes five sections:

1. Dashboard Overview
2. Exploratory Data Analysis
3. Demand Prediction
4. Model Comparison
5. Model Explainability

## 📁 Project Structure

```text
EV_Charging_Demand_Analysis/
│
├── dashboard/
│   └── app.py
│
├── data/
│   ├── ChargingRecords.csv
│   ├── cleaned_charging_records.csv
│   └── model_ready_dataset.csv
│
├── models/
│   ├── best_regression_model.pkl
│   └── best_classification_model.pkl
│
├── notebooks/
│
├── outputs/
│   ├── charts/
│   ├── feature_importance.csv
│   ├── regression_model_comparison.csv
│   └── classification_model_comparison.csv
│
├── src/
│   ├── 01_data_inspection.py
│   ├── 02_check_data_quality.py
│   ├── 03_data_cleaning.py
│   ├── 04_eda_analysis.py
│   ├── 05_feature_engineering.py
│   ├── 06_regression_models.py
│   ├── 07_classification_models.py
│   ├── 08_model_evaluation.py
│   └── 09_model_explainability.py
│
├── PROJECT_FINDINGS.md
├── README.md
└── requirements.txt
```

## ⚙️ Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/YOUR-USERNAME/YOUR-REPOSITORY.git
```

### 2. Open the project folder

```bash
cd EV_Charging_Demand_Analysis
```

### 3. Create a virtual environment

```bash
python -m venv venv
```

### 4. Activate the environment

Windows PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

### 5. Install dependencies

```bash
pip install -r requirements.txt
```

### 6. Run the dashboard

```bash
python -m streamlit run dashboard/app.py
```

The application will normally open at:

`http://localhost:8501`

## 📌 Results and Findings

- LightGBM performed best among the evaluated regression algorithms.
- LightGBM achieved the highest F1 score among the evaluated classification algorithms.
- Time-related features were important in demand classification.
- SHAP and LIME provided explanations of model behaviour.
- An interactive Streamlit dashboard was developed.

## ⚠️ Limitations

- Model prediction performance has room for improvement.
- Evaluation used a random train-test split.
- The application does not currently use live charging station information.
- Predictions are based on historical dataset patterns.

## 🚀 Future Enhancements

- Integrate real-time EV charging station data.
- Improve prediction accuracy.
- Add historical demand features.
- Implement GPS-based route planning.
- Integrate live charger availability.
- Add advance charging slot booking.
- Deploy the application online.

## 🏁 Conclusion

This project demonstrates how machine learning can be applied to EV charging demand analysis. It combines data preprocessing, exploratory analysis, regression, classification, model explainability and interactive visualization in one application.

---

**Project:** EV Charging Demand Prediction and Usage Pattern Analysis

**Tools:** Python, Machine Learning, SHAP, LIME and Streamlit