from __future__ import annotations

import argparse
import json

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.pipeline import Pipeline

from preprocess import (
    build_feature_profile,
    build_preprocessor,
    infer_feature_types,
    load_dataset,
    split_features_target,
    train_test_split_data,
)
from utils import ensure_parent_dir, save_pickle


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train employee attrition model")
    parser.add_argument("--data-path", default="data/employee_attrition.csv")
    parser.add_argument("--model-path", default="models/logistic_regression.pkl")
    parser.add_argument("--metrics-path", default="models/metrics.json")
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--c", type=float, default=1.0, help="Inverse regularization strength")
    return parser.parse_args()


def evaluate(y_true, y_pred) -> dict:
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "classification_report": classification_report(y_true, y_pred, output_dict=True),
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
    }


def main() -> None:
    args = parse_args()

    df = load_dataset(args.data_path)
    X, y = split_features_target(df)
    numeric_features, categorical_features = infer_feature_types(X)
    feature_profile = build_feature_profile(X, numeric_features, categorical_features)

    X_train, X_test, y_train, y_test = train_test_split_data(
        X, y, test_size=args.test_size, random_state=args.random_state
    )

    preprocessor = build_preprocessor(numeric_features, categorical_features)
    model = LogisticRegression(
        C=args.c,
        max_iter=2500,
        class_weight="balanced",
        random_state=args.random_state,
    )

    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", model),
        ]
    )

    pipeline.fit(X_train, y_train)

    train_pred = pipeline.predict(X_train)
    test_pred = pipeline.predict(X_test)

    metrics = {
        "train": evaluate(y_train, train_pred),
        "test": evaluate(y_test, test_pred),
        "config": {
            "test_size": args.test_size,
            "random_state": args.random_state,
            "C": args.c,
        },
    }

    artifact = {
        "pipeline": pipeline,
        **feature_profile,
    }

    model_path = save_pickle(artifact, args.model_path)
    metrics_path = ensure_parent_dir(args.metrics_path)
    with metrics_path.open("w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    print("Training complete")
    print(f"Saved model: {model_path}")
    print(f"Saved metrics: {metrics_path}")
    print("Test metrics:")
    print(
        json.dumps(
            {
                "accuracy": metrics["test"]["accuracy"],
                "precision": metrics["test"]["precision"],
                "recall": metrics["test"]["recall"],
                "f1": metrics["test"]["f1"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
