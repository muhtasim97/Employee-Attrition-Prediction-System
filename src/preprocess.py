from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from utils import resolve_path

TARGET_COLUMN = "Attrition"
NON_FEATURE_COLUMNS = {
    "EmployeeNumber",
    "EmployeeCount",
    "Over18",
    "StandardHours",
}


def load_dataset(csv_path: str | Path) -> pd.DataFrame:
    path = resolve_path(csv_path)
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found at {path}. Place the IBM HR CSV at data/employee_attrition.csv"
        )

    df = pd.read_csv(path)
    if df.empty:
        raise ValueError("Dataset is empty. Please add rows to employee_attrition.csv")
    if TARGET_COLUMN not in df.columns:
        raise ValueError(f"Target column '{TARGET_COLUMN}' is missing from dataset")
    return df


def split_features_target(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    y = (
        df[TARGET_COLUMN]
        .astype(str)
        .str.strip()
        .str.lower()
        .map({"yes": 1, "no": 0})
    )
    if y.isna().any():
        raise ValueError("Target column must contain only Yes/No values")

    drop_columns = [TARGET_COLUMN, *[c for c in NON_FEATURE_COLUMNS if c in df.columns]]
    X = df.drop(columns=drop_columns)
    return X, y.astype(int)


def infer_feature_types(X: pd.DataFrame) -> tuple[list[str], list[str]]:
    numeric_features = X.select_dtypes(include=["number"]).columns.tolist()
    categorical_features = [c for c in X.columns if c not in numeric_features]
    return numeric_features, categorical_features


def build_preprocessor(
    numeric_features: list[str], categorical_features: list[str]
) -> ColumnTransformer:
    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_features),
            ("cat", categorical_transformer, categorical_features),
        ]
    )
    return preprocessor


def train_test_split_data(
    X: pd.DataFrame,
    y: pd.Series,
    test_size: float,
    random_state: int,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    return train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )


def build_feature_profile(
    X: pd.DataFrame,
    numeric_features: list[str],
    categorical_features: list[str],
) -> dict[str, Any]:
    defaults: dict[str, Any] = {}
    category_options: dict[str, list[str]] = {}

    for col in numeric_features:
        defaults[col] = float(X[col].median()) if X[col].notna().any() else 0.0

    for col in categorical_features:
        series = X[col].dropna().astype(str)
        options = sorted(series.unique().tolist())
        category_options[col] = options
        defaults[col] = series.mode().iloc[0] if not series.empty else "Unknown"

    return {
        "feature_order": X.columns.tolist(),
        "numeric_features": numeric_features,
        "categorical_features": categorical_features,
        "defaults": defaults,
        "category_options": category_options,
    }
