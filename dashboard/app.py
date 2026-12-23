
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.express as px

from pathlib import Path

# ==========================================
# 1. PROJECT PATHS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = BASE_DIR / "data" / "model_ready_dataset.csv"

REGRESSION_MODEL_PATH = (
    BASE_DIR / "models" / "best_regression_model.pkl"
)

CLASSIFICATION_MODEL_PATH = (
    BASE_DIR / "models" / "best_classification_model.pkl"
)

OUTPUT_DIR = BASE_DIR / "outputs"
CHART_DIR = OUTPUT_DIR / "charts"


# ==========================================
# 2. PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="EV SmartCharge Analytics",
    page_icon="🔋",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ==========================================
# 3. CUSTOM CSS
# ==========================================

st.markdown("""
<style>

.main {
    background-color: #f7f9fc;
}

h1 {
    color: #14532d;
    font-weight: 700;
}

h2, h3 {
    color: #166534;
}

[data-testid="stMetric"] {
    background-color: #ffffff;
    color: #222222;
    padding: 20px;
    border-radius: 12px;
    border: 1px solid #e5e7eb;
}

[data-testid="stMetricLabel"],
[data-testid="stMetricValue"],
[data-testid="stMetricLabel"] p {
    color: #222222 !important;
}

[data-testid="stMetricDelta"] {
    color: #166534 !important;
}

.stButton button {
    border-radius: 8px;
}

</style>
""", unsafe_allow_html=True)


# ==========================================
# 4. LOAD DATASET
# ==========================================

@st.cache_data
def load_data():

    return pd.read_csv(DATA_PATH)


# ==========================================
# 5. LOAD TRAINED MODELS
# ==========================================

@st.cache_resource
def load_models():

    regression_model = joblib.load(
        REGRESSION_MODEL_PATH
    )

    classification_model = joblib.load(
        CLASSIFICATION_MODEL_PATH
    )

    return regression_model, classification_model


try:

    df = load_data()

    regression_model, classification_model = load_models()

except Exception as error:

    st.error(f"Unable to load project files: {error}")
    st.stop()


# ==========================================
# 6. SIDEBAR NAVIGATION
# ==========================================

st.sidebar.title("🔋 EV SmartCharge Analytics")

st.sidebar.write(
    "EV Charging Demand Prediction and Usage Pattern Analysis"
)

st.sidebar.divider()

page = st.sidebar.radio(
    "Navigation",
    [
        "Dashboard Overview",
        "Exploratory Data Analysis",
        "Demand Prediction",
        "Model Comparison",
        "Model Explainability"
    ]
)

st.sidebar.divider()

st.sidebar.info(
    "Machine Learning Project\n\n"
    "EV Charging Demand Analysis"
)


# ==========================================
# 7. MAIN HEADER
# ==========================================

st.title("🔋 EV Charging Demand Analysis")

st.write(
    "Explore EV charging patterns, understand demand "
    "and predict future charging demand."
)

st.divider()


# ==========================================
# PAGE 1: DASHBOARD OVERVIEW
# ==========================================

if page == "Dashboard Overview":

    st.header("Project Overview")

    total_records = len(df)

    average_demand = df["Demand"].mean()

    highest_demand = df["Demand"].max()

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Total Records",
        f"{total_records:,}"
    )

    col2.metric(
        "Average Demand",
        f"{average_demand:.2f}"
    )

    col3.metric(
        "Highest Demand",
        f"{highest_demand:.2f}"
    )

    st.divider()

    st.subheader("Dataset Preview")

    st.dataframe(
        df.head(10),
        use_container_width=True
    )

    st.subheader("Project Information")

    st.write("""
    This project analyzes EV charging usage patterns
    and develops machine learning models to predict
    charging demand.

    **Main objectives:**

    - Analyze EV charging usage patterns.
    - Predict charging demand using regression.
    - Classify Normal Demand and High Demand.
    - Compare multiple machine learning algorithms.
    - Identify important prediction features.
    - Explain model predictions using SHAP and LIME.
    """)

    st.subheader("Project Dataset Information")

    info1, info2 = st.columns(2)

    info1.metric(
        "Dataset Rows",
        f"{df.shape[0]:,}"
    )

    info2.metric(
        "Dataset Columns",
        df.shape[1]
    )


# ==========================================
# PAGE 2: EXPLORATORY DATA ANALYSIS
# ==========================================

elif page == "Exploratory Data Analysis":

    st.header("Exploratory Data Analysis")

    # LOCATION ANALYSIS

    st.subheader("Average Demand by Location")

    location_data = (
        df.groupby("Location")["Demand"]
        .mean()
        .reset_index()
        .sort_values("Demand", ascending=False)
    )

    fig1 = px.bar(
        location_data,
        x="Location",
        y="Demand",
        color="Demand",
        title="Average Charging Demand by Location",
        text_auto=".2f"
    )

    st.plotly_chart(
        fig1,
        use_container_width=True
    )

    # HOURLY ANALYSIS

    st.subheader("Average Demand by Hour")

    hourly_data = (
        df.groupby("Hour")["Demand"]
        .mean()
        .reset_index()
    )

    fig2 = px.line(
        hourly_data,
        x="Hour",
        y="Demand",
        markers=True,
        title="Hourly Charging Demand"
    )

    st.plotly_chart(
        fig2,
        use_container_width=True
    )

    # CHARGER TYPE ANALYSIS

    st.subheader("Charger Type Usage")

    charger_data = (
        df["ChargerType"]
        .value_counts()
        .reset_index()
    )

    charger_data.columns = [
        "Charger Type",
        "Count"
    ]

    fig3 = px.pie(
        charger_data,
        names="Charger Type",
        values="Count",
        title="Charger Type Distribution"
    )

    st.plotly_chart(
        fig3,
        use_container_width=True
    )

    # DEMAND DISTRIBUTION

    st.subheader("Demand Distribution")

    fig4 = px.histogram(
        df,
        x="Demand",
        nbins=40,
        title="Distribution of Charging Demand"
    )

    st.plotly_chart(
        fig4,
        use_container_width=True
    )

    # MONTHLY ANALYSIS

    st.subheader("Average Demand by Month")

    monthly_data = (
        df.groupby("Month")["Demand"]
        .mean()
        .reset_index()
    )

    fig5 = px.bar(
        monthly_data,
        x="Month",
        y="Demand",
        title="Monthly Average Charging Demand",
        text_auto=".2f"
    )

    st.plotly_chart(
        fig5,
        use_container_width=True
    )

    # WEEKDAY ANALYSIS

    st.subheader("Weekday vs Weekend Demand")

    weekend_data = (
        df.groupby("IsWeekend")["Demand"]
        .mean()
        .reset_index()
    )

    weekend_data["Day Type"] = weekend_data[
        "IsWeekend"
    ].map({
        0: "Weekday",
        1: "Weekend"
    })

    fig6 = px.bar(
        weekend_data,
        x="Day Type",
        y="Demand",
        color="Day Type",
        title="Average Demand: Weekday vs Weekend"
    )

    st.plotly_chart(
        fig6,
        use_container_width=True
    )


# ==========================================
# PAGE 3: DEMAND PREDICTION
# ==========================================

elif page == "Demand Prediction":

    st.header("EV Charging Demand Prediction")

    st.write(
        "Enter the charging session details "
        "to predict expected demand."
    )

    st.info(
        "The predictions use your previously trained "
        "LightGBM regression and classification models."
    )

    with st.form("prediction_form"):

        col1, col2 = st.columns(2)

        with col1:

            charger_company = st.selectbox(
                "Charger Company",
                sorted(df["ChargerCompany"].dropna().unique().tolist())
            )

            location = st.selectbox(
                "Location",
                sorted(df["Location"].dropna().unique().tolist())
            )

            charger_type = st.selectbox(
                "Charger Type",
                sorted(df["ChargerType"].dropna().unique().tolist())
            )

            month = st.selectbox(
                "Month",
                list(range(1, 13))
            )

            day = st.selectbox(
                "Day of Month",
                list(range(1, 32))
            )

        with col2:

            hour = st.slider(
                "Charging Hour",
                min_value=0,
                max_value=23,
                value=18
            )

            day_of_week = st.selectbox(
                "Day of Week",
                options=list(range(7)),
                format_func=lambda x: [
                    "Monday",
                    "Tuesday",
                    "Wednesday",
                    "Thursday",
                    "Friday",
                    "Saturday",
                    "Sunday"
                ][x]
            )

            is_weekend = st.checkbox(
                "Is Weekend?",
                value=False
            )

            time_period = st.selectbox(
                "Time Period",
                sorted(df["TimePeriod"].dropna().unique().tolist())
            )

        submitted = st.form_submit_button(
            "Predict Charging Demand",
            use_container_width=True
        )

    if submitted:

        input_data = pd.DataFrame([{

            "ChargerCompany": charger_company,

            "Location": location,

            "ChargerType": charger_type,

            "Month": month,

            "Day": day,

            "Hour": hour,

            "DayOfWeek": day_of_week,

            "IsWeekend": int(is_weekend),

            "TimePeriod": time_period

        }])

        try:

            # REGRESSION PREDICTION

            regression_prediction = (
                regression_model.predict(input_data)[0]
            )

            # CLASSIFICATION PREDICTION

            classification_prediction = (
                classification_model.predict(input_data)[0]
            )

            probabilities = (
                classification_model.predict_proba(input_data)[0]
            )

            st.divider()

            st.subheader("Prediction Results")

            result1, result2 = st.columns(2)

            with result1:

                st.metric(
                    "Predicted Charging Demand",
                    f"{regression_prediction:.2f}"
                )

            with result2:

                demand_label = (
                    "High Demand"
                    if classification_prediction == 1
                    else "Normal Demand"
                )

                st.metric(
                    "Predicted Demand Category",
                    demand_label
                )

            st.subheader("Classification Probabilities")

            probability_df = pd.DataFrame({

                "Demand Category": [
                    "Normal Demand",
                    "High Demand"
                ],

                "Probability": probabilities

            })

            fig = px.bar(
                probability_df,
                x="Demand Category",
                y="Probability",
                color="Demand Category",
                title="Demand Classification Probability"
            )

            fig.update_yaxes(
                tickformat=".0%",
                range=[0, 1]
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

            st.success("Prediction completed successfully!")

            st.caption(
                "These are model-based predictions. "
                "They do not represent live charging station "
                "availability or guaranteed future demand."
            )

        except Exception as error:

            st.error(
                f"Prediction failed: {error}"
            )


# ==========================================
# PAGE 4: MODEL COMPARISON
# ==========================================

elif page == "Model Comparison":

    st.header("Machine Learning Model Comparison")

    # REGRESSION RESULTS

    regression_results_path = (
        OUTPUT_DIR / "regression_model_comparison.csv"
    )

    st.subheader("Regression Model Results")

    if regression_results_path.exists():

        regression_results = pd.read_csv(
            regression_results_path
        )

        st.dataframe(
            regression_results,
            use_container_width=True
        )

        if "RMSE" in regression_results.columns:

            fig1 = px.bar(
                regression_results.sort_values("RMSE"),
                x="Model",
                y="RMSE",
                color="RMSE",
                title="Regression Model RMSE Comparison"
            )

            st.plotly_chart(
                fig1,
                use_container_width=True
            )

        if "R2 Score" in regression_results.columns:

            fig2 = px.bar(
                regression_results.sort_values(
                    "R2 Score",
                    ascending=False
                ),
                x="Model",
                y="R2 Score",
                title="Regression Model R² Comparison"
            )

            st.plotly_chart(
                fig2,
                use_container_width=True
            )

    else:

        st.warning(
            "Regression results file not found."
        )

    st.divider()

    # CLASSIFICATION RESULTS

    classification_results_path = (
        OUTPUT_DIR / "classification_model_comparison.csv"
    )

    st.subheader("Classification Model Results")

    if classification_results_path.exists():

        classification_results = pd.read_csv(
            classification_results_path
        )

        st.dataframe(
            classification_results,
            use_container_width=True
        )

        if "Accuracy" in classification_results.columns:

            fig3 = px.bar(
                classification_results.sort_values(
                    "Accuracy",
                    ascending=False
                ),
                x="Model",
                y="Accuracy",
                color="Accuracy",
                title="Classification Model Accuracy Comparison"
            )

            st.plotly_chart(
                fig3,
                use_container_width=True
            )

        if "F1 Score" in classification_results.columns:

            fig4 = px.bar(
                classification_results.sort_values(
                    "F1 Score",
                    ascending=False
                ),
                x="Model",
                y="F1 Score",
                title="Classification Model F1 Score Comparison"
            )

            st.plotly_chart(
                fig4,
                use_container_width=True
            )

    else:

        st.warning(
            "Classification results file not found."
        )


# ==========================================
# PAGE 5: MODEL EXPLAINABILITY
# ==========================================

elif page == "Model Explainability":

    st.header("Model Explainability")

    st.write(
        "Understand how different features influence "
        "machine learning model predictions."
    )

    # SHAP FEATURE IMPORTANCE

    st.subheader("SHAP Feature Importance")

    shap_importance_path = (
        CHART_DIR / "shap_feature_importance.png"
    )

    if shap_importance_path.exists():

        st.image(
            str(shap_importance_path),
            use_container_width=True
        )

    else:

        st.warning(
            "SHAP feature importance chart not found."
        )

    # SHAP SUMMARY

    st.subheader("SHAP Summary Plot")

    shap_summary_path = (
        CHART_DIR / "shap_summary.png"
    )

    if shap_summary_path.exists():

        st.image(
            str(shap_summary_path),
            use_container_width=True
        )

    else:

        st.warning(
            "SHAP summary chart not found."
        )

    # LIME EXPLANATION

    st.subheader("LIME Individual Prediction Explanation")

    lime_path = (
        CHART_DIR / "lime_explanation.png"
    )

    if lime_path.exists():

        st.image(
            str(lime_path),
            use_container_width=True
        )

    else:

        st.warning(
            "LIME explanation chart not found."
        )

    # FEATURE IMPORTANCE TABLE

    importance_path = (
        OUTPUT_DIR / "feature_importance.csv"
    )

    if importance_path.exists():

        st.subheader("LightGBM Feature Importance")

        importance_df = pd.read_csv(
            importance_path
        )

        st.dataframe(
            importance_df.head(15),
            use_container_width=True
        )

    # MODEL EVALUATION CHARTS

    st.divider()

    st.subheader("Model Evaluation")

    confusion_path = (
        CHART_DIR / "confusion_matrix.png"
    )

    roc_path = (
        CHART_DIR / "roc_curve.png"
    )

    col1, col2 = st.columns(2)

    with col1:

        if confusion_path.exists():

            st.image(
                str(confusion_path),
                caption="LightGBM Confusion Matrix",
                use_container_width=True
            )

    with col2:

        if roc_path.exists():

            st.image(
                str(roc_path),
                caption="LightGBM ROC Curve",
                use_container_width=True
            )


# ==========================================
# FOOTER
# ==========================================

st.divider()

st.markdown(
    """
    <div style="text-align:center; color:gray;">

    <b>EV Charging Demand Prediction and Usage Pattern Analysis</b>

    <br>

    Machine Learning Project

    </div>
    """,
    unsafe_allow_html=True
)
