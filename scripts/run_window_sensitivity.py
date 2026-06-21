#!/usr/bin/env python3
"""Run early-warning window sensitivity for prediction and top-k support gaps."""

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
from src.simulation import topk_intervention_metrics
from src.splits import random_row_split, student_group_split, temporal_presentation_split


GROUP_COLUMNS = ["disability", "imd_bucket", "highest_education", "age_bucket", "gender"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default="OULAD")
    parser.add_argument("--label", default="unsuccessful", choices=["unsuccessful", "withdrawal", "fail_only"])
    parser.add_argument("--model", default="hgb")
    parser.add_argument("--feature-sets", nargs="+", default=["full", "sensitive_removed", "behavior_only"])
    parser.add_argument("--split", default="student_group", choices=["student_group", "random", "temporal"])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--windows", nargs="+", type=int, default=[0, 30, 60, 90])
    parser.add_argument("--k-values", nargs="+", type=float, default=[0.05, 0.10, 0.20, 0.30])
    parser.add_argument("--min-group-size", type=int, default=80)
    parser.add_argument("--max-rows", type=int, default=0)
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


def build_for_window(data_dir: Path, window: int) -> pd.DataFrame:
    assessment_windows = [] if window == 0 else [window]
    return build_student_course_dataset(
        data_dir,
        vle_windows=[window],
        assessment_windows=assessment_windows,
    )


def summarize_topk(topk: pd.DataFrame) -> pd.DataFrame:
    rows = []
    if topk.empty:
        return pd.DataFrame()
    for keys, part in topk.groupby(["window", "feature_set", "group_column", "k"]):
        window, feature_set, group_column, k = keys
        row = {
            "window": window,
            "feature_set": feature_set,
            "group_column": group_column,
            "k": k,
        }
        for metric in ["support_recall", "false_alarm_burden", "resource_share", "selected_rate"]:
            values = part[metric].dropna()
            if values.empty:
                continue
            row[f"{metric}_gap"] = float(values.max() - values.min())
            row[f"{metric}_max_group"] = str(part.loc[values.idxmax(), "group"])
            row[f"{metric}_min_group"] = str(part.loc[values.idxmin(), "group"])
        rows.append(row)
    return pd.DataFrame(rows)


def main() -> None:
    args = parse_args()
    ensure_project_dirs(ROOT)
    tag = args.tag or datetime.now().strftime("%Y%m%d_%H%M%S")
    exp_id = f"exp_08_window_sensitivity_{tag}"
    label_col = label_column(args.label)

    overall_rows = []
    gap_rows = []
    topk_rows = []
    for window in args.windows:
        df = build_for_window(ROOT / args.data_dir, window)
        if args.max_rows and args.max_rows < len(df):
            df = df.sample(args.max_rows, random_state=args.seed).reset_index(drop=True)
        feature_sets = make_feature_sets(df)
        train_idx, test_idx = choose_split(df, args.split, args.seed)
        train = df.loc[train_idx].copy()
        test = df.loc[test_idx].copy()
        for feature_set in args.feature_sets:
            model, y_score, y_pred, threshold = fit_predict_binary(
                train,
                test,
                feature_sets[feature_set],
                label_col,
                model_name=args.model,
                seed=args.seed,
            )
            pred = prediction_frame(test, label_col, y_score, y_pred)
            overall, subgroup, gaps = audit_predictions(pred, min_group_size=args.min_group_size)
            for frame in [overall, gaps]:
                if frame.empty:
                    continue
                frame.insert(0, "threshold", threshold)
                frame.insert(0, "model", args.model)
                frame.insert(0, "feature_set", feature_set)
                frame.insert(0, "split", args.split)
                frame.insert(0, "label", args.label)
                frame.insert(0, "window", window)
            overall_rows.append(overall)
            if not gaps.empty:
                gap_rows.append(gaps)

            for group_col in GROUP_COLUMNS:
                metrics = topk_intervention_metrics(
                    pred,
                    score_col="risk_score",
                    outcome_col="y_true",
                    group_col=group_col,
                    k_values=args.k_values,
                    min_group_size=args.min_group_size,
                )
                if metrics.empty:
                    continue
                metrics.insert(0, "group_column", group_col)
                metrics.insert(0, "threshold", threshold)
                metrics.insert(0, "model", args.model)
                metrics.insert(0, "feature_set", feature_set)
                metrics.insert(0, "split", args.split)
                metrics.insert(0, "label", args.label)
                metrics.insert(0, "window", window)
                topk_rows.append(metrics)

    overall_df = pd.concat(overall_rows, ignore_index=True) if overall_rows else pd.DataFrame()
    gaps_df = pd.concat(gap_rows, ignore_index=True) if gap_rows else pd.DataFrame()
    topk_df = pd.concat(topk_rows, ignore_index=True) if topk_rows else pd.DataFrame()
    topk_summary = summarize_topk(topk_df)

    overall_path = ROOT / "results" / "tables" / f"{exp_id}_overall.csv"
    gaps_path = ROOT / "results" / "tables" / f"{exp_id}_gaps.csv"
    topk_path = ROOT / "results" / "tables" / f"{exp_id}_topk.csv"
    topk_summary_path = ROOT / "results" / "tables" / f"{exp_id}_topk_summary.csv"
    write_csv(overall_df, overall_path)
    write_csv(gaps_df, gaps_path)
    write_csv(topk_df, topk_path)
    write_csv(topk_summary, topk_summary_path)

    report_path = ROOT / "docs" / "experiments" / "exp_08_window_sensitivity.md"
    report_path.write_text(
        f"""# EXP-08 Window Sensitivity

## Purpose
Check whether the intervention-fairness story depends on late assessment information by rerunning prediction and top-k support simulation at early-warning windows.

## Configuration
- Label: `{args.label}`
- Model: `{args.model}`
- Split: `{args.split}`
- Seed: `{args.seed}`
- Windows: `{args.windows}`
- Feature sets: `{', '.join(args.feature_sets)}`
- k values: `{args.k_values}`

## Outputs
- `{overall_path.relative_to(ROOT)}`
- `{gaps_path.relative_to(ROOT)}`
- `{topk_path.relative_to(ROOT)}`
- `{topk_summary_path.relative_to(ROOT)}`

## Interpretation Rule
If AUC and top-k support-recall gaps only become strong at day 60/90, the paper must frame the model as mid-course support triage rather than early warning.
""",
        encoding="utf-8",
    )

    signal = "none"
    if not topk_summary.empty and "support_recall_gap" in topk_summary:
        max_gap = float(topk_summary["support_recall_gap"].max())
        if max_gap >= 0.15:
            signal = "strong"
        elif max_gap >= 0.10:
            signal = "medium"
        elif max_gap >= 0.05:
            signal = "weak"
    append_registry(
        ROOT / "docs" / "experiments" / "experiment_registry.md",
        exp_id,
        "deployment-boundary audit",
        "complete",
        signal,
        [
            str(overall_path.relative_to(ROOT)),
            str(topk_summary_path.relative_to(ROOT)),
            str(report_path.relative_to(ROOT)),
        ],
        "Early-warning window sensitivity generated.",
    )


if __name__ == "__main__":
    main()
