#!/usr/bin/env python3
"""Run top-k intervention robustness checks across seeds, splits, and feature sets."""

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
from src.registry import append_registry
from src.simulation import topk_intervention_metrics
from src.splits import random_row_split, student_group_split, temporal_presentation_split


GROUP_COLUMNS = ["disability", "imd_bucket", "highest_education", "age_bucket", "gender"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default="OULAD")
    parser.add_argument("--labels", nargs="+", default=["unsuccessful"])
    parser.add_argument("--splits", nargs="+", default=["student_group", "temporal"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[7, 13, 42])
    parser.add_argument("--model", default="hgb")
    parser.add_argument("--feature-sets", nargs="+", default=["full", "sensitive_removed", "proxy_controlled", "behavior_only"])
    parser.add_argument("--k-values", nargs="+", type=float, default=[0.05, 0.10, 0.20, 0.30])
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
    raise KeyError(f"Unknown split {split}; expected student_group, random, or temporal")


def gap_summary(topk: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for keys, part in topk.groupby(["label", "split", "seed", "feature_set", "group_column", "k"]):
        label, split, seed, feature_set, group_column, k = keys
        row = {
            "label": label,
            "split": split,
            "seed": seed,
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
    gaps = pd.DataFrame(rows)
    if gaps.empty:
        return gaps
    metric_cols = [c for c in gaps.columns if c.endswith("_gap")]
    group_cols = ["label", "split", "feature_set", "group_column", "k"]
    summary = (
        gaps.groupby(group_cols)[metric_cols]
        .agg(["mean", "min", "max"])
        .reset_index()
    )
    summary.columns = ["_".join(c).rstrip("_") if isinstance(c, tuple) else c for c in summary.columns]
    return summary


def contribution_signal(summary: pd.DataFrame) -> str:
    if summary.empty or "support_recall_gap_mean" not in summary.columns:
        return "none"
    max_gap = float(summary["support_recall_gap_mean"].max())
    if max_gap >= 0.15:
        return "strong"
    if max_gap >= 0.10:
        return "medium"
    if max_gap >= 0.05:
        return "weak"
    return "none"


def main() -> None:
    args = parse_args()
    ensure_project_dirs(ROOT)
    tag = args.tag or datetime.now().strftime("%Y%m%d_%H%M%S")
    exp_id = f"exp_06_topk_robustness_{tag}"
    df = build_student_course_dataset(ROOT / args.data_dir)
    if args.max_rows and args.max_rows < len(df):
        df = df.sample(args.max_rows, random_state=42).reset_index(drop=True)
    feature_sets = make_feature_sets(df)

    rows = []
    for label in args.labels:
        label_col = label_column(label)
        for split in args.splits:
            for seed in args.seeds:
                train_idx, test_idx = split_indices(df, split, seed)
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
                        metrics.insert(0, "seed", seed)
                        metrics.insert(0, "split", split)
                        metrics.insert(0, "label", label)
                        rows.append(metrics)

    topk = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()
    summary = gap_summary(topk) if not topk.empty else pd.DataFrame()

    topk_path = ROOT / "results" / "tables" / f"{exp_id}_topk.csv"
    summary_path = ROOT / "results" / "tables" / f"{exp_id}_summary.csv"
    latest_summary_path = ROOT / "results" / "tables" / "topk_robustness_summary.csv"
    write_csv(topk, topk_path)
    write_csv(summary, summary_path)
    write_csv(summary, latest_summary_path)

    report_path = ROOT / "docs" / "experiments" / "exp_06_topk_robustness.md"
    report_path.write_text(
        f"""# EXP-06 Top-k Robustness

## Purpose
Check whether intervention-facing support-list gaps persist across seeds, splits, and feature sets.

## Configuration
- Labels: `{', '.join(args.labels)}`
- Splits: `{', '.join(args.splits)}`
- Seeds: `{args.seeds}`
- Model: `{args.model}`
- Feature sets: `{', '.join(args.feature_sets)}`
- k values: `{args.k_values}`

## Outputs
- `{topk_path.relative_to(ROOT)}`
- `{summary_path.relative_to(ROOT)}`
- `{latest_summary_path.relative_to(ROOT)}` latest summary mirror

## Interpretation Rule
Mean support-recall gap >= 10pp across robustness conditions is a medium candidate signal; >= 15pp is strong.
""",
        encoding="utf-8",
    )
    append_registry(
        ROOT / "docs" / "experiments" / "experiment_registry.md",
        exp_id,
        "robustness audit",
        "complete",
        contribution_signal(summary),
        [str(topk_path.relative_to(ROOT)), str(summary_path.relative_to(ROOT)), str(latest_summary_path.relative_to(ROOT)), str(report_path.relative_to(ROOT))],
        "Top-k intervention robustness generated across seeds, splits, and feature sets.",
    )


if __name__ == "__main__":
    main()
