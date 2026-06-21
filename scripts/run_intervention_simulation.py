#!/usr/bin/env python3
"""Run top-k support-allocation audit top-k intervention fairness simulation."""

from __future__ import annotations

import argparse
from datetime import datetime
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data import ensure_project_dirs, write_csv
from src.fairness import prediction_frame
from src.features import build_student_course_dataset, label_column, make_feature_sets
from src.models import fit_predict_binary
from src.plots import save_barplot
from src.registry import append_registry
from src.simulation import topk_intervention_metrics
from src.splits import student_group_split


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default="OULAD")
    parser.add_argument("--label", default="unsuccessful", choices=["unsuccessful", "withdrawal", "fail_only"])
    parser.add_argument("--model", default="hgb")
    parser.add_argument("--feature-set", default="full")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--min-group-size", type=int, default=80)
    parser.add_argument("--k-values", nargs="+", type=float, default=[0.05, 0.10, 0.20, 0.30])
    parser.add_argument("--max-rows", type=int, default=0)
    parser.add_argument("--tag", default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    ensure_project_dirs(ROOT)
    tag = args.tag or datetime.now().strftime("%Y%m%d_%H%M%S")
    exp_id = f"exp_04_intervention_fairness_{tag}"
    df = build_student_course_dataset(ROOT / args.data_dir)
    if args.max_rows and args.max_rows < len(df):
        df = df.sample(args.max_rows, random_state=args.seed).reset_index(drop=True)
    label_col = label_column(args.label)
    features = make_feature_sets(df)[args.feature_set]
    train_idx, test_idx = student_group_split(df, seed=args.seed)
    train = df.loc[train_idx].copy()
    test = df.loc[test_idx].copy()
    model, y_score, y_pred, threshold = fit_predict_binary(train, test, features, label_col, args.model, args.seed)
    pred = prediction_frame(test, label_col, y_score, y_pred)

    all_rows = []
    for group_col in ["disability", "imd_bucket", "highest_education", "age_bucket", "gender"]:
        metrics = topk_intervention_metrics(
            pred,
            score_col="risk_score",
            outcome_col="y_true",
            group_col=group_col,
            k_values=args.k_values,
            min_group_size=args.min_group_size,
        )
        if not metrics.empty:
            metrics.insert(0, "group_column", group_col)
            all_rows.append(metrics)
    result = pd.concat(all_rows, ignore_index=True) if all_rows else pd.DataFrame()
    result.insert(0, "model", args.model)
    result.insert(0, "feature_set", args.feature_set)
    result.insert(0, "label", args.label)

    table_path = ROOT / "results" / "tables" / f"{exp_id}_topk.csv"
    write_csv(result, table_path)
    plot_path = ROOT / "results" / "figures" / f"{exp_id}_support_recall_gap.png"
    gap_rows = []
    for (group_col, k), part in result.groupby(["group_column", "k"]):
        values = part["support_recall"].dropna()
        if not values.empty:
            gap_rows.append({"group_column": group_col, "k": k, "support_recall_gap": values.max() - values.min()})
    gap_df = pd.DataFrame(gap_rows)
    if not gap_df.empty:
        save_barplot(gap_df, x="group_column", y="support_recall_gap", hue="k", path=plot_path, title="Top-k support recall gap by group column")

    report_path = ROOT / "docs" / "experiments" / "exp_04_intervention_fairness.md"
    report_path.write_text(
        f"""# EXP-04 Intervention Fairness

## Purpose
Translate risk scores into student-support consequences through top-k support-list simulation.

## Configuration
- Label: `{args.label}`
- Model: `{args.model}`
- Feature set: `{args.feature_set}`
- k values: `{args.k_values}`

## Outputs
- `{table_path.relative_to(ROOT)}`
- `{plot_path.relative_to(ROOT) if plot_path.exists() else 'no plot generated'}`

## Interpretation Rule
Support recall or false alarm burden gaps >= 10 percentage points are medium-to-strong education-facing signals, especially if robust in robustness audit.
""",
        encoding="utf-8",
    )
    append_registry(
        ROOT / "docs" / "experiments" / "experiment_registry.md",
        exp_id,
        "top-k support-allocation audit",
        "complete",
        "to-review",
        [str(table_path.relative_to(ROOT)), str(report_path.relative_to(ROOT))],
        "Top-k intervention simulation generated; compare with top-k robustness when available.",
    )


if __name__ == "__main__":
    main()
