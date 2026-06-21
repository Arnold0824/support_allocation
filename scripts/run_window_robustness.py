#!/usr/bin/env python3
"""Run window-specific robustness checks across seeds for top-k support gaps."""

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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default="OULAD")
    parser.add_argument("--label", default="unsuccessful", choices=["unsuccessful", "withdrawal", "fail_only"])
    parser.add_argument("--model", default="hgb")
    parser.add_argument("--feature-sets", nargs="+", default=["full", "sensitive_removed", "behavior_only"])
    parser.add_argument("--split", default="student_group", choices=["student_group", "random", "temporal"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[7, 13, 42])
    parser.add_argument("--windows", nargs="+", type=int, default=[0, 30, 60, 90])
    parser.add_argument("--group-columns", nargs="+", default=["highest_education"])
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


def topk_gap_rows(topk: pd.DataFrame) -> pd.DataFrame:
    rows = []
    if topk.empty:
        return pd.DataFrame()
    for keys, part in topk.groupby(["window", "split", "seed", "feature_set", "group_column", "k"]):
        window, split, seed, feature_set, group_column, k = keys
        row = {
            "window": int(window),
            "split": split,
            "seed": int(seed),
            "feature_set": feature_set,
            "group_column": group_column,
            "k": float(k),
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


def aggregate_summary(overall: pd.DataFrame, topk_gaps: pd.DataFrame) -> pd.DataFrame:
    rows = []
    if not overall.empty:
        for keys, part in overall.groupby(["window", "split", "feature_set"]):
            window, split, feature_set = keys
            rows.append(
                {
                    "table": "overall",
                    "window": int(window),
                    "split": split,
                    "feature_set": feature_set,
                    "group_column": "",
                    "k": "",
                    "metric": "auc",
                    "mean": float(part["auc"].mean()),
                    "min": float(part["auc"].min()),
                    "max": float(part["auc"].max()),
                    "n_conditions": int(len(part)),
                }
            )
    if not topk_gaps.empty:
        metric_cols = [c for c in topk_gaps.columns if c.endswith("_gap")]
        for keys, part in topk_gaps.groupby(["window", "split", "feature_set", "group_column", "k"]):
            window, split, feature_set, group_column, k = keys
            for metric_col in metric_cols:
                values = part[metric_col].dropna()
                if values.empty:
                    continue
                rows.append(
                    {
                        "table": "topk_gap",
                        "window": int(window),
                        "split": split,
                        "feature_set": feature_set,
                        "group_column": group_column,
                        "k": float(k),
                        "metric": metric_col,
                        "mean": float(values.mean()),
                        "min": float(values.min()),
                        "max": float(values.max()),
                        "n_conditions": int(len(values)),
                    }
                )
    return pd.DataFrame(rows)


def contribution_signal(summary: pd.DataFrame) -> str:
    if summary.empty:
        return "none"
    support = summary[
        (summary["metric"] == "support_recall_gap")
        & (summary["group_column"] == "highest_education")
    ]
    if support.empty:
        return "none"
    if float(support["min"].max()) >= 0.15:
        return "strong"
    if float(support["min"].max()) >= 0.10:
        return "medium"
    if float(support["mean"].max()) >= 0.10:
        return "weak"
    return "none"


def main() -> None:
    args = parse_args()
    ensure_project_dirs(ROOT)
    tag = args.tag or datetime.now().strftime("%Y%m%d_%H%M%S")
    exp_id = f"exp_08_window_robustness_{tag}"
    label_col = label_column(args.label)

    overall_rows = []
    topk_rows = []
    for window in args.windows:
        df = build_for_window(ROOT / args.data_dir, window)
        if args.max_rows and args.max_rows < len(df):
            df = df.sample(args.max_rows, random_state=42).reset_index(drop=True)
        feature_sets = make_feature_sets(df)
        seeds = args.seeds if args.split != "temporal" else [args.seeds[0]]
        for seed in seeds:
            train_idx, test_idx = choose_split(df, args.split, seed)
            train = df.loc[train_idx].copy()
            test = df.loc[test_idx].copy()
            for feature_set in args.feature_sets:
                model, y_score, y_pred, threshold = fit_predict_binary(
                    train,
                    test,
                    feature_sets[feature_set],
                    label_col,
                    model_name=args.model,
                    seed=seed,
                )
                pred = prediction_frame(test, label_col, y_score, y_pred)
                overall, _subgroup, _gaps = audit_predictions(pred, min_group_size=args.min_group_size)
                if not overall.empty:
                    overall.insert(0, "threshold", threshold)
                    overall.insert(0, "model", args.model)
                    overall.insert(0, "feature_set", feature_set)
                    overall.insert(0, "seed", seed)
                    overall.insert(0, "split", args.split)
                    overall.insert(0, "label", args.label)
                    overall.insert(0, "window", window)
                    overall_rows.append(overall)
                for group_col in args.group_columns:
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
                    metrics.insert(0, "seed", seed)
                    metrics.insert(0, "split", args.split)
                    metrics.insert(0, "label", args.label)
                    metrics.insert(0, "window", window)
                    topk_rows.append(metrics)

    overall_df = pd.concat(overall_rows, ignore_index=True) if overall_rows else pd.DataFrame()
    topk_df = pd.concat(topk_rows, ignore_index=True) if topk_rows else pd.DataFrame()
    topk_gaps = topk_gap_rows(topk_df)
    summary = aggregate_summary(overall_df, topk_gaps)

    overall_path = ROOT / "results" / "tables" / f"{exp_id}_overall.csv"
    topk_path = ROOT / "results" / "tables" / f"{exp_id}_topk.csv"
    topk_gaps_path = ROOT / "results" / "tables" / f"{exp_id}_topk_gaps.csv"
    summary_path = ROOT / "results" / "tables" / f"{exp_id}_summary.csv"
    write_csv(overall_df, overall_path)
    write_csv(topk_df, topk_path)
    write_csv(topk_gaps, topk_gaps_path)
    write_csv(summary, summary_path)

    report_path = ROOT / "docs" / "experiments" / "exp_08_window_robustness.md"
    report_path.write_text(
        f"""# EXP-08 Window Robustness

## Purpose
Check whether early-to-mid course timing claims survive multiple random student-group splits.

## Configuration
- Label: `{args.label}`
- Model: `{args.model}`
- Split: `{args.split}`
- Seeds: `{args.seeds if args.split != 'temporal' else [args.seeds[0]]}`
- Windows: `{args.windows}`
- Feature sets: `{', '.join(args.feature_sets)}`
- Group columns: `{', '.join(args.group_columns)}`
- k values: `{args.k_values}`

## Outputs
- `{overall_path.relative_to(ROOT)}`
- `{topk_path.relative_to(ROOT)}`
- `{topk_gaps_path.relative_to(ROOT)}`
- `{summary_path.relative_to(ROOT)}`

## Interpretation Rule
Day-30 claims are stronger when AUC remains above 0.75 and the same support-recall gap direction appears across seeds. A top-k gap is stronger when the minimum across seeds remains at least 10 percentage points.
""",
        encoding="utf-8",
    )

    append_registry(
        ROOT / "docs" / "experiments" / "experiment_registry.md",
        exp_id,
        "deployment-boundary audit",
        "complete",
        contribution_signal(summary),
        [
            str(summary_path.relative_to(ROOT)),
            str(report_path.relative_to(ROOT)),
        ],
        "Window-specific robustness generated across seeds.",
    )


if __name__ == "__main__":
    main()
