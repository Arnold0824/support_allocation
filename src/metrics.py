"""Model performance and fairness metrics for OULAD experiments."""

from __future__ import annotations

from typing import Mapping

import numpy as np
import pandas as pd
from sklearn.metrics import (
    balanced_accuracy_score,
    brier_score_loss,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def safe_auc(y_true, y_score) -> float:
    """Return AUC or NaN when a group has only one outcome class."""
    y_true = np.asarray(y_true)
    if len(np.unique(y_true)) < 2:
        return float("nan")
    return float(roc_auc_score(y_true, y_score))


def threshold_by_prevalence(y_score, prevalence: float) -> float:
    """Choose a risk threshold so the predicted-positive rate matches prevalence."""
    if not 0 < prevalence < 1:
        return 0.5
    return float(np.quantile(np.asarray(y_score), 1 - prevalence))


def binary_classification_metrics(y_true, y_score, y_pred) -> dict[str, float]:
    """Compute overall binary prediction metrics."""
    y_true = np.asarray(y_true).astype(int)
    y_score = np.asarray(y_score).astype(float)
    y_pred = np.asarray(y_pred).astype(int)
    return {
        "n": float(len(y_true)),
        "prevalence": float(y_true.mean()) if len(y_true) else float("nan"),
        "auc": safe_auc(y_true, y_score),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "brier": float(brier_score_loss(y_true, y_score)),
        "selected_rate": float(y_pred.mean()) if len(y_pred) else float("nan"),
    }


def _rates_for_mask(y_true: np.ndarray, y_score: np.ndarray, y_pred: np.ndarray) -> Mapping[str, float]:
    positives = y_true == 1
    negatives = y_true == 0
    tp = int(((y_pred == 1) & positives).sum())
    fp = int(((y_pred == 1) & negatives).sum())
    tn = int(((y_pred == 0) & negatives).sum())
    fn = int(((y_pred == 0) & positives).sum())
    pos_n = int(positives.sum())
    neg_n = int(negatives.sum())
    return {
        "n": float(len(y_true)),
        "base_rate": float(y_true.mean()) if len(y_true) else float("nan"),
        "auc": safe_auc(y_true, y_score),
        "tp": float(tp),
        "fp": float(fp),
        "tn": float(tn),
        "fn": float(fn),
        "tpr": float(tp / pos_n) if pos_n else float("nan"),
        "fnr": float(fn / pos_n) if pos_n else float("nan"),
        "fpr": float(fp / neg_n) if neg_n else float("nan"),
        "precision": float(tp / (tp + fp)) if (tp + fp) else float("nan"),
        "selected_rate": float(y_pred.mean()) if len(y_pred) else float("nan"),
        "mean_score": float(y_score.mean()) if len(y_score) else float("nan"),
        "calibration_gap": float(y_score.mean() - y_true.mean()) if len(y_true) else float("nan"),
        "brier": float(brier_score_loss(y_true, y_score)) if len(np.unique(y_true)) > 1 else float("nan"),
    }


def group_fairness_metrics(
    y_true,
    y_score,
    y_pred,
    groups,
    min_group_size: int = 50,
) -> pd.DataFrame:
    """Compute model performance and error rates for each group."""
    frame = pd.DataFrame(
        {
            "y_true": np.asarray(y_true).astype(int),
            "y_score": np.asarray(y_score).astype(float),
            "y_pred": np.asarray(y_pred).astype(int),
            "group": pd.Series(groups).astype("object").fillna("missing").to_numpy(),
        }
    )
    rows = []
    for group, part in frame.groupby("group", dropna=False):
        if len(part) < min_group_size:
            continue
        row = dict(_rates_for_mask(part["y_true"].to_numpy(), part["y_score"].to_numpy(), part["y_pred"].to_numpy()))
        row["group"] = str(group)
        rows.append(row)
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows).set_index("group").sort_index()


def gap_summary(group_metrics: pd.DataFrame, metric_cols: list[str] | None = None) -> pd.DataFrame:
    """Summarize max-min group gaps for selected metrics."""
    if group_metrics.empty:
        return pd.DataFrame()
    if metric_cols is None:
        metric_cols = ["auc", "fnr", "fpr", "tpr", "selected_rate", "calibration_gap"]
    rows = []
    for metric in metric_cols:
        if metric not in group_metrics.columns:
            continue
        values = group_metrics[metric].dropna()
        if values.empty:
            continue
        rows.append(
            {
                "metric": metric,
                "min": float(values.min()),
                "max": float(values.max()),
                "gap": float(values.max() - values.min()),
                "min_group": str(values.idxmin()),
                "max_group": str(values.idxmax()),
            }
        )
    return pd.DataFrame(rows)
