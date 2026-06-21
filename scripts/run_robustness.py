#!/usr/bin/env python3
"""Run robustness audit robustness checks across seeds, labels, and splits."""

from __future__ import annotations

import argparse
from datetime import datetime
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data import ensure_project_dirs, write_csv
from src.fairness import audit_predictions, prediction_frame
from src.features import build_student_course_dataset, label_column, make_feature_sets
from src.models import fit_predict_binary
from src.registry import append_registry
from src.splits import random_row_split, student_group_split, temporal_presentation_split


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default="OULAD")
    parser.add_argument("--seeds", nargs="+", type=int, default=[7, 13, 42])
    parser.add_argument("--labels", nargs="+", default=["unsuccessful", "withdrawal", "fail_only"])
    parser.add_argument("--splits", nargs="+", default=["student_group", "temporal"])
    parser.add_argument("--model", default="hgb")
    parser.add_argument("--feature-set", default="full")
    parser.add_argument("--min-group-size", type=int, default=80)
    parser.add_argument("--max-rows", type=int, default=0)
    parser.add_argument("--tag", default=None)
    return parser.parse_args()


def split_indices(df: pd.DataFrame, split: str, seed: int):
    if split == "student_group":
        return student_group_split(df, seed=seed)
    if split == "random":
        return random_row_split(df, seed=seed)
    if split == "temporal":
        return temporal_presentation_split(df)
    raise KeyError(split)


def main() -> None:
    args = parse_args()
    ensure_project_dirs(ROOT)
    tag = args.tag or datetime.now().strftime("%Y%m%d_%H%M%S")
    exp_id = f"exp_06_robustness_{tag}"
    df = build_student_course_dataset(ROOT / args.data_dir)
    if args.max_rows and args.max_rows < len(df):
        df = df.sample(args.max_rows, random_state=42).reset_index(drop=True)
    features = make_feature_sets(df)[args.feature_set]
    overall_rows = []
    gap_rows = []
    for label in args.labels:
        label_col = label_column(label)
        for split in args.splits:
            for seed in args.seeds:
                train_idx, test_idx = split_indices(df, split, seed)
                train = df.loc[train_idx].copy()
                test = df.loc[test_idx].copy()
                model, y_score, y_pred, threshold = fit_predict_binary(
                    train,
                    test,
                    features,
                    label_col,
                    model_name=args.model,
                    seed=seed,
                )
                pred = prediction_frame(test, label_col, y_score, y_pred)
                overall, subgroup, gaps = audit_predictions(pred, min_group_size=args.min_group_size)
                overall.insert(0, "seed", seed)
                overall.insert(0, "split", split)
                overall.insert(0, "label", label)
                overall["threshold"] = threshold
                overall_rows.append(overall)
                if not gaps.empty:
                    gaps.insert(0, "seed", seed)
                    gaps.insert(0, "split", split)
                    gaps.insert(0, "label", label)
                    gap_rows.append(gaps)

    overall_path = ROOT / "results" / "tables" / f"{exp_id}_overall.csv"
    gaps_path = ROOT / "results" / "tables" / f"{exp_id}_gaps.csv"
    summary_path = ROOT / "results" / "tables" / f"{exp_id}_summary.csv"
    latest_summary_path = ROOT / "results" / "tables" / "robustness_summary.csv"
    overall_df = pd.concat(overall_rows, ignore_index=True) if overall_rows else pd.DataFrame()
    gaps_df = pd.concat(gap_rows, ignore_index=True) if gap_rows else pd.DataFrame()
    write_csv(overall_df, overall_path)
    write_csv(gaps_df, gaps_path)
    if not gaps_df.empty:
        summary = (
            gaps_df.groupby(["label", "split", "group_column", "metric"])
            .agg(mean_gap=("gap", "mean"), min_gap=("gap", "min"), max_gap=("gap", "max"), n=("gap", "size"))
            .reset_index()
        )
    else:
        summary = pd.DataFrame()
    write_csv(summary, summary_path)
    write_csv(summary, latest_summary_path)
    report_path = ROOT / "docs" / "experiments" / "exp_06_robustness.md"
    report_path.write_text(
        f"""# EXP-06 Robustness

## Purpose
Check whether candidate fairness signals persist across labels, seeds, and deployment-oriented splits.

## Configuration
- Labels: `{', '.join(args.labels)}`
- Splits: `{', '.join(args.splits)}`
- Seeds: `{args.seeds}`
- Model: `{args.model}`
- Feature set: `{args.feature_set}`

## Outputs
- `{overall_path.relative_to(ROOT)}`
- `{gaps_path.relative_to(ROOT)}`
- `{summary_path.relative_to(ROOT)}`
- `{latest_summary_path.relative_to(ROOT)}` latest summary mirror

## Interpretation Rule
Only signals with stable direction across labels/splits/seeds should enter the paper's core argument. Unstable results remain negative or boundary evidence.
""",
        encoding="utf-8",
    )
    append_registry(
        ROOT / "docs" / "experiments" / "experiment_registry.md",
        exp_id,
        "robustness audit",
        "complete",
        "to-review",
        [str(summary_path.relative_to(ROOT)), str(latest_summary_path.relative_to(ROOT)), str(report_path.relative_to(ROOT))],
        "Robustness tables generated; interpretation should compare signal direction across conditions.",
    )


if __name__ == "__main__":
    main()
