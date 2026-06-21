"""Fairness audit orchestration helpers."""

from __future__ import annotations

import pandas as pd

from src.metrics import binary_classification_metrics, gap_summary, group_fairness_metrics


DEFAULT_GROUP_COLUMNS = ["disability", "imd_bucket", "highest_education", "age_bucket", "gender"]


def prediction_frame(test: pd.DataFrame, label_col: str, y_score, y_pred) -> pd.DataFrame:
    out = test.copy()
    out["y_true"] = out[label_col].astype(int)
    out["risk_score"] = y_score
    out["risk_pred"] = y_pred
    return out


def audit_predictions(
    pred_df: pd.DataFrame,
    group_cols: list[str] | None = None,
    min_group_size: int = 50,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Return overall, subgroup, and max-min gap metrics."""
    if group_cols is None:
        group_cols = DEFAULT_GROUP_COLUMNS
    overall = pd.DataFrame(
        [
            binary_classification_metrics(
                pred_df["y_true"].to_numpy(),
                pred_df["risk_score"].to_numpy(),
                pred_df["risk_pred"].to_numpy(),
            )
        ]
    )
    group_rows = []
    gap_rows = []
    for group_col in group_cols:
        if group_col not in pred_df.columns:
            continue
        grouped = group_fairness_metrics(
            pred_df["y_true"].to_numpy(),
            pred_df["risk_score"].to_numpy(),
            pred_df["risk_pred"].to_numpy(),
            pred_df[group_col],
            min_group_size=min_group_size,
        )
        if grouped.empty:
            continue
        grouped = grouped.reset_index().rename(columns={"index": "group"})
        grouped.insert(0, "group_column", group_col)
        group_rows.append(grouped)
        gaps = gap_summary(grouped.set_index("group"))
        if not gaps.empty:
            gaps.insert(0, "group_column", group_col)
            gap_rows.append(gaps)
    subgroup = pd.concat(group_rows, ignore_index=True) if group_rows else pd.DataFrame()
    gaps = pd.concat(gap_rows, ignore_index=True) if gap_rows else pd.DataFrame()
    return overall, subgroup, gaps
