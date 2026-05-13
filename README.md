# Employee Attrition Prediction System

End-to-end machine learning project to predict whether an employee is likely to leave the company.

## Project Structure

- `data/employee_attrition.csv`: input dataset (IBM HR Analytics format)
- `notebooks/analysis.ipynb`: EDA notebook
- `src/preprocess.py`: preprocessing, feature typing, and profile metadata
- `src/train.py`: train Logistic Regression model and save artifacts
- `src/predict.py`: run single-record prediction from JSON input
- `app/streamlit_app.py`: Streamlit UI for interactive prediction
- `models/logistic_regression.pkl`: trained model artifact (generated after training)
- `models/metrics.json`: evaluation metrics (generated after training)

## Setup

1. Create a virtual environment and activate it.
2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Replace the placeholder CSV with the real IBM HR dataset:

- File path: `data/employee_attrition.csv`
- Target column must be: `Attrition` with `Yes`/`No`

## Train

```bash
python src/train.py
```

Optional arguments:

```bash
python src/train.py --test-size 0.25 --random-state 42 --c 0.7
```

Outputs:

- `models/logistic_regression.pkl`
- `models/metrics.json`

## Predict from CLI

```bash
python src/predict.py --input-file sample_input.json
```

You will get JSON output like:

```json
{
  "attrition_prediction": "Yes",
  "attrition_probability": 0.7342
}
```

## Run Streamlit App

```bash
streamlit run app/streamlit_app.py
```

## Model Details

- Algorithm: Logistic Regression
- Handles missing values through imputers
- Encodes categorical columns using one-hot encoding
- Scales numeric columns with standardization
- Uses class balancing to improve minority-class recall

## Notes

- Current CSV file is a header-only placeholder.
- Add the real dataset rows before training.
- The app auto-builds form fields from model metadata saved at training time.

## Next Improvements

1. Add Random Forest, XGBoost, and SVM comparison.
2. Add SHAP explainability.
3. Add feature importance and model comparison dashboard.
4. Add unit tests for preprocessing and prediction contracts.
