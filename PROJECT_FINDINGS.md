
# EV Charging Demand Prediction and Usage Pattern Analysis

## 1. Project Overview

This project analyzes Electric Vehicle (EV) charging usage patterns and applies machine learning techniques to predict charging demand.

The main objectives are:
- Analyze EV charging usage patterns.
- Predict charging demand using regression models.
- Classify charging demand into Normal Demand and High Demand.
- Compare different machine learning algorithms.
- Identify important features influencing demand.
- Explain predictions using SHAP and LIME.
- Develop an interactive Streamlit dashboard.

## 2. Dataset Information

Original dataset:
- Original records: 72,856
- Original columns: 13
- Missing values: 0
- Duplicate records: 13
- Negative duration records: 17

After data cleaning:
- Final records: 72,826
- Final columns: 19
- Missing values: 0
- Negative durations: 0

## 3. Data Cleaning

The following operations were performed:
- Removed 13 duplicate records.
- Removed 17 invalid negative-duration records.
- Converted datetime columns into datetime format.
- Created additional time-based features.
- Saved the cleaned dataset.

Output:
`data/cleaned_charging_records.csv`

## 4. Exploratory Data Analysis

The following analyses were performed:
- Average demand by location.
- Charger type usage distribution.
- Average demand by hour.
- Average demand by month.
- Weekday versus weekend demand.
- Duration versus demand.
- Demand distribution.

Key observations:
- Accommodation locations showed the highest average demand in the location analysis.
- Bus garages and camping locations also showed relatively high average demand.
- Charging demand was relatively high during late-night hours.
- Demand was comparatively lower during some late-morning hours.

These observations describe the analyzed dataset and do not establish future demand patterns.

## 5. Feature Engineering

Created time-based features:
- Year
- Month
- Day
- Hour
- DayOfWeek
- IsWeekend
- TimePeriod

Selected model input features:
- ChargerCompany
- Location
- ChargerType
- Month
- Day
- Hour
- DayOfWeek
- IsWeekend
- TimePeriod

Target variable:
- Demand

Final model-ready dataset:
`data/model_ready_dataset.csv`

Total records: 72,826

## 6. Regression Model Results

Six regression algorithms were compared.

| Model | MAE | RMSE | R² |
|---|---:|---:|---:|
| LightGBM | 9.326 | 12.387 | 0.149 |
| XGBoost | 9.328 | 12.410 | 0.145 |
| Gradient Boosting | 9.451 | 12.520 | 0.130 |
| Linear Regression | 9.732 | 12.804 | 0.090 |
| Random Forest | 9.875 | 13.153 | 0.040 |
| Decision Tree | 10.031 | 13.631 | -0.031 |

Best regression model: LightGBM

LightGBM achieved the lowest RMSE of approximately 12.39.

Its R² score was approximately 0.149, indicating that the model explains a limited proportion of demand variation.

## 7. Classification Model Results

Demand categories were created using the median demand threshold.

Median demand: 14.1

- 0 = Normal Demand
- 1 = High Demand

Class distribution:
- Normal Demand: 36,387
- High Demand: 36,439

Seven classification algorithms were compared.

| Model | Accuracy | Precision | Recall | F1 Score | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| LightGBM | 0.6613 | 0.6471 | 0.7106 | 0.6774 | 0.7198 |
| XGBoost | 0.6596 | 0.6493 | 0.6948 | 0.6713 | 0.7181 |
| SVM | 0.6352 | 0.6342 | 0.6401 | 0.6371 | 0.6766 |
| Random Forest | 0.6320 | 0.6298 | 0.6416 | 0.6356 | 0.6819 |
| Logistic Regression | 0.6340 | 0.6347 | 0.6327 | 0.6337 | 0.6765 |
| Decision Tree | 0.6298 | 0.6343 | 0.6142 | 0.6241 | 0.6657 |
| KNN | 0.6122 | 0.6104 | 0.6220 | 0.6161 | 0.6493 |

Best classification model: LightGBM

Performance:
- Accuracy: 66.13%
- Precision: 64.71%
- Recall: 71.06%
- F1 Score: 67.74%
- ROC-AUC: 71.98%

## 8. Model Evaluation

The best classification model was evaluated using:

- Confusion Matrix
- Classification Report
- ROC Curve
- Feature Importance

Confusion Matrix:

| Actual / Predicted | Normal | High |
|---|---:|---:|
| Normal | 4,454 | 2,824 |
| High | 2,109 | 5,179 |

Correct predictions: 9,633 out of 14,566 test records.

ROC-AUC: 0.720

## 9. Model Explainability

Two explainability techniques were implemented.

### SHAP

SHAP was used to understand feature influence across a sample of model predictions.

Important features included:
- Hour
- Charger Type
- Charger Company
- Time Period
- Location
- Month

### LIME

LIME was used to explain an individual model prediction and identify features supporting or opposing the High Demand prediction.

Generated outputs:
- shap_summary.png
- shap_feature_importance.png
- lime_explanation.png
- lime_explanation.html

## 10. Streamlit Dashboard

An interactive Streamlit dashboard was developed.

Dashboard sections:
1. Dashboard Overview
2. Exploratory Data Analysis
3. Demand Prediction
4. Model Comparison
5. Model Explainability

The dashboard displays dataset statistics, interactive visualizations, trained model predictions, comparison results and explainability charts.

## 11. Project Limitations

- Regression performance is limited, with an R² score of approximately 0.149.
- Classification performance is moderate.
- Evaluation used a random train-test split rather than a chronological future-data split.
- Historical demand and real-time station availability are not currently integrated.
- The dashboard predictions are based on the available dataset and trained models.
- The application is not yet connected to live EV charging stations or booking services.

## 12. Future Enhancements

- Integrate real-time charging station information.
- Include historical demand information as predictive features.
- Evaluate models using chronological train-test splitting.
- Improve prediction performance.
- Add GPS-based route planning.
- Add charging station availability information.
- Implement user booking functionality.
- Deploy the dashboard online.

## 13. Conclusion

This project demonstrates the application of machine learning in EV charging demand analysis.

Multiple regression and classification algorithms were developed and compared. LightGBM achieved the best results in both tasks among the evaluated models.

SHAP and LIME were used to understand model behaviour, and a Streamlit dashboard was developed to make the analysis and predictions accessible through an interactive interface.

The project provides a foundation for further development of intelligent EV charging demand analysis systems.
