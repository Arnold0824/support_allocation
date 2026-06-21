"""Intervention-oriented fairness simulations."""

from __future__ import annotations

import math
from typing import Iterable

import pandas as pd


def topk_intervention_metrics(
    df: pd.DataFrame,
    score_col: str,
    outcome_col: str,
    group_col: str,
    k_values: Iterable[float] = (0.05, 0.10, 0.20, 0.30),
    min_group_size: int = 50,
) -> pd.DataFrame:
    """Translate risk scores into top-k support-list outcomes by group."""
    required = {score_col, outcome_col, group_col}
    missing = required - set(df.columns)
    if missing:
        raise KeyError(f"Missing columns for intervention simulation: {sorted(missing)}")

    work = df[[score_col, outcome_col, group_col]].copy()
    work[group_col] = work[group_col].astype("object").fillna("missing")
    work[outcome_col] = work[outcome_col].astype(int)
    rows = []
    n_total = len(work)
    if n_total == 0:
        return pd.DataFrame()

    for k in k_values:
        if not 0 < k <= 1:
            raise ValueError(f"k must be in (0, 1], got {k}")
        selected_n = max(1, int(math.ceil(n_total * k)))
        selected_idx = work.nlargest(selected_n, score_col).index
        work_k = work.copy()
        work_k["selected"] = work_k.index.isin(selected_idx).astype(int)
        for group, part in work_k.groupby(group_col, dropna=False):
            if len(part) < min_group_size:
                continue
            positives = part[outcome_col] == 1
            negatives = part[outcome_col] == 0
            selected = part["selected"] == 1
            support_recall = float((selected & positives).sum() / positives.sum()) if positives.sum() else float("nan")
            false_alarm = float((selected & negatives).sum() / negatives.sum()) if negatives.sum() else float("nan")
            resource_share = float(selected.sum() / selected_n) if selected_n else float("nan")
            burden = float((selected & negatives).sum())
            benefit = float((selected & positives).sum())
            rows.append(
                {
                    "k": float(k),
                    "selected_n": float(selected_n),
                    "group": str(group),
                    "n": float(len(part)),
                    "base_rate": float(part[outcome_col].mean()),
                    "selected_rate": float(selected.mean()),
                    "support_recall": support_recall,
                    "false_alarm_burden": false_alarm,
                    "resource_share": resource_share,
                    "benefit_to_burden_ratio": float(benefit / burden) if burden else float("inf"),
                    "benefit_count": benefit,
                    "burden_count": burden,
                }
            )
    return pd.DataFrame(rows)
