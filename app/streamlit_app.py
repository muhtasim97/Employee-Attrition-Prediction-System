from __future__ import annotations

import re
from pathlib import Path

import pandas as pd
import streamlit as st

# Allow importing from src when running with streamlit.
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from utils import load_pickle  # noqa: E402


MODEL_PATH = Path(__file__).resolve().parents[1] / "models" / "logistic_regression.pkl"


def _label(feature: str) -> str:
    """Convert camelCase/PascalCase column names to space-separated labels."""
    return re.sub(r"(?<=[a-z0-9])(?=[A-Z])", " ", feature)


@st.cache_resource
def load_artifact(path: str):
    return load_pickle(path)


# Pre-fill profiles derived from dataset analysis
HIGH_RISK_PROFILE: dict = {
    "Age": 26,
    "DailyRate": 500,
    "DistanceFromHome": 15,
    "Education": 2,
    "EnvironmentSatisfaction": 1,
    "HourlyRate": 50,
    "JobInvolvement": 1,
    "JobLevel": 1,
    "JobSatisfaction": 1,
    "MonthlyIncome": 2500,
    "MonthlyRate": 10000,
    "NumCompaniesWorked": 5,
    "PercentSalaryHike": 11,
    "PerformanceRating": 3,
    "RelationshipSatisfaction": 1,
    "StockOptionLevel": 0,
    "TotalWorkingYears": 4,
    "TrainingTimesLastYear": 2,
    "WorkLifeBalance": 1,
    "YearsAtCompany": 2,
    "YearsInCurrentRole": 1,
    "YearsSinceLastPromotion": 0,
    "YearsWithCurrManager": 1,
    "BusinessTravel": "Travel_Frequently",
    "Department": "Research & Development",
    "EducationField": "Life Sciences",
    "Gender": "Male",
    "JobRole": "Laboratory Technician",
    "MaritalStatus": "Single",
    "OverTime": "Yes",
}

LOW_RISK_PROFILE: dict = {
    "Age": 42,
    "DailyRate": 900,
    "DistanceFromHome": 3,
    "Education": 3,
    "EnvironmentSatisfaction": 4,
    "HourlyRate": 75,
    "JobInvolvement": 4,
    "JobLevel": 3,
    "JobSatisfaction": 4,
    "MonthlyIncome": 8000,
    "MonthlyRate": 16000,
    "NumCompaniesWorked": 1,
    "PercentSalaryHike": 18,
    "PerformanceRating": 3,
    "RelationshipSatisfaction": 4,
    "StockOptionLevel": 2,
    "TotalWorkingYears": 15,
    "TrainingTimesLastYear": 3,
    "WorkLifeBalance": 4,
    "YearsAtCompany": 10,
    "YearsInCurrentRole": 7,
    "YearsSinceLastPromotion": 3,
    "YearsWithCurrManager": 6,
    "BusinessTravel": "Travel_Rarely",
    "Department": "Research & Development",
    "EducationField": "Life Sciences",
    "Gender": "Female",
    "JobRole": "Sales Executive",
    "MaritalStatus": "Married",
    "OverTime": "No",
}


def main() -> None:
    st.set_page_config(page_title="Employee Attrition Predictor", page_icon="📊", layout="wide")
    st.title("Employee Attrition Prediction System")
    st.caption("Logistic Regression model trained on IBM HR Analytics-style data")

    if not MODEL_PATH.exists():
        st.warning("Model not found. Train first using: python src/train.py")
        st.stop()

    artifact = load_artifact(str(MODEL_PATH))
    defaults = artifact["defaults"]
    feature_order = artifact["feature_order"]
    numeric_features = set(artifact["numeric_features"])
    category_options = artifact["category_options"]

    # --- Prefill controls ---
    st.subheader("Quick Fill")
    st.markdown(
        """
        <style>
        div[data-testid="stHorizontalBlock"] > div:has(button) {
            padding-left: 0 !important;
            padding-right: 4px !important;
        }
        div[data-testid="stHorizontalBlock"] > div:has(button):last-child {
            padding-right: 0 !important;
        }
        button[kind="secondary"][data-testid="baseButton-secondary"] {
            background-color: #e8f0fe;
            border: 1px solid #4a7cdc;
            color: #1a3c6e;
        }
        button[kind="secondary"][data-testid="baseButton-secondary"]:hover {
            background-color: #c5d8fc;
            border-color: #1a3c6e;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )
    col_risk, col_no_risk, col_reset = st.columns([1, 1, 1])
    if col_risk.button("Fill High Risk Profile", use_container_width=True):
        st.session_state["prefill"] = HIGH_RISK_PROFILE
    if col_no_risk.button("Fill Low Risk Profile", use_container_width=True):
        st.session_state["prefill"] = LOW_RISK_PROFILE
    if col_reset.button("Reset to Defaults", use_container_width=True):
        st.session_state.pop("prefill", None)

    prefill = st.session_state.get("prefill", {})

    with st.form("prediction_form"):
        st.subheader("Employee Inputs")
        columns = st.columns(5)
        form_data = {}

        for i, feature in enumerate(feature_order):
            col = columns[i % 5]
            with col:
                if feature in numeric_features:
                    value = float(prefill.get(feature, defaults.get(feature, 0.0)))
                    form_data[feature] = st.number_input(_label(feature), value=value)
                else:
                    options = category_options.get(feature) or [str(defaults.get(feature, "Unknown"))]
                    default_value = str(prefill.get(feature, defaults.get(feature, options[0])))
                    default_index = options.index(default_value) if default_value in options else 0
                    form_data[feature] = st.selectbox(_label(feature), options, index=default_index)

        submitted = st.form_submit_button("Predict Attrition")

    if submitted:
        df = pd.DataFrame([form_data], columns=feature_order)
        prediction = int(artifact["pipeline"].predict(df)[0])
        probability = float(artifact["pipeline"].predict_proba(df)[0][1])

        st.subheader("Prediction Result")
        if prediction == 1:
            st.error(f"Yes - Employee may leave (risk: {probability:.2%})")
        else:
            st.success(f"No - Employee likely stays (risk: {probability:.2%})")

        st.progress(min(max(probability, 0.0), 1.0), text="Attrition risk probability")


if __name__ == "__main__":
    main()
