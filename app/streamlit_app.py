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

    with st.form("prediction_form"):
        st.subheader("Employee Inputs")
        columns = st.columns(2)
        form_data = {}

        for i, feature in enumerate(feature_order):
            col = columns[i % 2]
            with col:
                if feature in numeric_features:
                    value = float(defaults.get(feature, 0.0))
                    form_data[feature] = st.number_input(_label(feature), value=value)
                else:
                    options = category_options.get(feature) or [str(defaults.get(feature, "Unknown"))]
                    default_value = str(defaults.get(feature, options[0]))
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
