from __future__ import annotations

import argparse
import json

import pandas as pd

from utils import load_pickle


TARGET_LABELS = {1: "Yes", 0: "No"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Predict employee attrition")
    parser.add_argument("--model-path", default="models/logistic_regression.pkl")
    parser.add_argument(
        "--input-file",
        required=True,
        help="Path to JSON file containing one employee record",
    )
    return parser.parse_args()


def _build_input_row(payload: dict, artifact: dict) -> pd.DataFrame:
    row = {}
    numeric = set(artifact["numeric_features"])
    defaults = artifact["defaults"]

    for feature in artifact["feature_order"]:
        value = payload.get(feature, defaults.get(feature))
        if feature in numeric and value is not None:
            value = float(value)
        elif value is not None:
            value = str(value)
        row[feature] = value

    return pd.DataFrame([row], columns=artifact["feature_order"])


def main() -> None:
    args = parse_args()

    artifact = load_pickle(args.model_path)
    with open(args.input_file, "r", encoding="utf-8") as f:
        payload = json.load(f)

    df = _build_input_row(payload, artifact)
    pipeline = artifact["pipeline"]

    pred = int(pipeline.predict(df)[0])
    proba = float(pipeline.predict_proba(df)[0][1])

    result = {
        "attrition_prediction": TARGET_LABELS[pred],
        "attrition_probability": round(proba, 4),
    }
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
