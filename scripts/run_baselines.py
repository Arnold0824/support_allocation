#!/usr/bin/env python3
"""Run baseline modelling audit baseline prediction and subgroup fairness audit."""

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
    parser.add_argument("--label", default="unsuccessful", choices=["unsuccessful", "withdrawal", "fail_only"])
    parser.add_argument("--split", default="student_group", choices=["student_group", "random", "temporal"])
    parser.add_argument("--models", nargs="+", default=["logreg", "random_forest", "hgb"])
    parser.add_argument("--feature-sets", nargs="+", default=["full", "sensitive_removed", "proxy_controlled", "behavior_only"])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--min-group-size", type=int, default=80)
    parser.add_argument("--max-rows", type=int, default=0, help="Optional smoke-test sample size; 0 means full data.")
    parser.add_argument("--tag", default=None)
    return parser.parse_args()


def choose_split(df: pd.DataFrame, split: str, seed: int):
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
    exp_id = f"exp_03_baseline_fairness_{tag}"
    df = build_student_course_dataset(ROOT / args.data_dir)
    if args.max_rows and args.max_rows < len(df):
        df = df.sample(args.max_rows, random_state=args.seed).reset_index(drop=True)
    label_col = label_column(args.label)
    feature_sets = make_feature_sets(df)
    train_idx, test_idx = choose_split(df, args.split, args.seed)
    train = df.loc[train_idx].copy()
    test = df.loc[test_idx].copy()

    overall_rows = []
    subgroup_rows = []
    gap_rows = []
    prediction_paths = []
    for feature_set in args.feature_sets:
        features = feature_sets[feature_set]
        for model_name in args.models:
            model, y_score, y_pred, threshold = fit_predict_binary(
                train,
                test,
                features,
                label_col,
                model_name=model_name,
                seed=args.seed,
            )
            pred = prediction_frame(test, label_col, y_score, y_pred)
            overall, subgroup, gaps = audit_predictions(pred, min_group_size=args.min_group_size)
            for frame in [overall, subgroup, gaps]:
                frame.insert(0, "model", model_name)
                frame.insert(0, "feature_set", feature_set)
                frame.insert(0, "split", args.split)
                frame.insert(0, "label", args.label)
            overall["threshold"] = threshold
            overall["n_features"] = len(features)
            overall_rows.append(overall)
            if not subgroup.empty:
                subgroup_rows.append(subgroup)
            if not gaps.empty:
                gap_rows.append(gaps)
            pred_path = ROOT / "results" / "runs" / f"{exp_id}_{args.label}_{args.split}_{feature_set}_{model_name}_predictions.csv"
            pred_cols = ["code_module", "code_presentation", "id_student", "final_result", label_col, "y_true", "risk_score", "risk_pred", "disability", "imd_bucket", "highest_education", "age_bucket", "gender"]
            write_csv(pred[[c for c in pred_cols if c in pred.columns]], pred_path)
            prediction_paths.append(pred_path)

    overall_path = ROOT / "results" / "tables" / f"{exp_id}_overall.csv"
    subgroup_path = ROOT / "results" / "tables" / f"{exp_id}_subgroup.csv"
    gaps_path = ROOT / "results" / "tables" / f"{exp_id}_gaps.csv"
    write_csv(pd.concat(overall_rows, ignore_index=True), overall_path)
    write_csv(pd.concat(subgroup_rows, ignore_index=True) if subgroup_rows else pd.DataFrame(), subgroup_path)
    write_csv(pd.concat(gap_rows, ignore_index=True) if gap_rows else pd.DataFrame(), gaps_path)

    report_path = ROOT / "docs" / "experiments" / "exp_03_baseline_fairness.md"
    report_path.write_text(
        f"""# EXP-03 Baseline Fairness

## Purpose
Establish whether OULAD risk prediction has usable predictive signal and whether overall performance masks subgroup error patterns.

## Configuration
- Label: `{args.label}`
- Split: `{args.split}`
- Seed: `{args.seed}`
- Models: `{', '.join(args.models)}`
- Feature sets: `{', '.join(args.feature_sets)}`

## Outputs
- `{overall_path.relative_to(ROOT)}`
- `{subgroup_path.relative_to(ROOT)}`
- `{gaps_path.relative_to(ROOT)}`
- prediction files: {len(prediction_paths)}

## Evidence Standard
AUC >= 0.75 means the model is usable enough for fairness discussion. Group gaps of 5pp/10pp/15pp are interpreted as weak/medium/strong education-facing signals.
""",
        encoding="utf-8",
    )
    append_registry(
        ROOT / "docs" / "experiments" / "experiment_registry.md",
        exp_id,
        "baseline modelling audit",
        "complete",
        "to-review",
        [str(overall_path.relative_to(ROOT)), str(subgroup_path.relative_to(ROOT)), str(gaps_path.relative_to(ROOT))],
        "Baseline and subgroup fairness tables generated; contribution rating requires interpretation.",
    )


if __name__ == "__main__":
    main()
