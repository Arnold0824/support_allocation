"""Model construction and prediction helpers."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.metrics import threshold_by_prevalence


def _one_hot_encoder() -> OneHotEncoder:
    try:
        return OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:
        return OneHotEncoder(handle_unknown="ignore", sparse=False)


def build_preprocessor(x: pd.DataFrame) -> ColumnTransformer:
    categorical = [c for c in x.columns if x[c].dtype == "object" or str(x[c].dtype).startswith("category")]
    numeric = [c for c in x.columns if c not in categorical]
    return ColumnTransformer(
        transformers=[
            ("cat", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")), ("onehot", _one_hot_encoder())]), categorical),
            ("num", Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]), numeric),
        ],
        sparse_threshold=0,
    )


def build_classifier(name: str, seed: int = 42):
    if name == "logreg":
        return LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            solver="liblinear",
            random_state=seed,
        )
    if name == "random_forest":
        return RandomForestClassifier(
            n_estimators=200,
            min_samples_leaf=10,
            class_weight="balanced_subsample",
            random_state=seed,
            n_jobs=-1,
        )
    if name == "hgb":
        return HistGradientBoostingClassifier(
            max_iter=160,
            learning_rate=0.06,
            l2_regularization=0.01,
            random_state=seed,
        )
    raise KeyError(f"Unknown model {name}; expected logreg, random_forest, or hgb")


def fit_predict_binary(
    train: pd.DataFrame,
    test: pd.DataFrame,
    features: list[str],
    label_col: str,
    model_name: str = "hgb",
    seed: int = 42,
) -> tuple[Pipeline, np.ndarray, np.ndarray, float]:
    """Fit a binary model and return probabilities, decisions, and threshold."""
    x_train = train[features].copy()
    x_test = test[features].copy()
    y_train = train[label_col].astype(int).to_numpy()
    preprocessor = build_preprocessor(x_train)
    classifier = build_classifier(model_name, seed)
    model = Pipeline([("preprocessor", preprocessor), ("classifier", classifier)])
    model.fit(x_train, y_train)
    y_score = model.predict_proba(x_test)[:, 1]
    threshold = threshold_by_prevalence(y_score, float(y_train.mean()))
    y_pred = (y_score >= threshold).astype(int)
    return model, y_score, y_pred, threshold
