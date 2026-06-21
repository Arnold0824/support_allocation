#!/usr/bin/env python3
"""Run leave-one-module-out robustness across early-warning windows."""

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
from src.splits import leave_one_module_out_splits


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default="OULAD")
    parser.add_argument("--label", default="unsuccessful", choices=["unsuccessful", "withdrawal", "fail_only"])
    parser.add_argument("--model", default="hgb")
    parser.add_argument("--feature-sets", nargs="+", default=["full", "sensitive_removed"])
    parser.add_argument("--windows", nargs="+", type=int, default=[0, 30, 60])
    parser.add_argument("--group-columns", nargs="+", default=["highest_education"])
    parser.add_argument("--k-values", nargs="+", type=float, default=[0.10, 0.20])
    parser.add_argument("--min-group-size", type=int, default=80)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-rows", type=int, default=0)
    parser.add_argument("--tag", default=None)
    return parser.parse_args()


def build_for_window(data_dir: Path, window: int) -> pd.DataFrame:
    assessment_windows = [] if window == 0 else [window]
    return build_student_course_dataset(
        data_dir,
        vle_windows=[window],
        assessment_windows=assessment_windows,
    )


def lomo_window_topk_gap_rows(topk: pd.DataFrame) -> pd.DataFrame:
    rows = []
    if topk.empty:
        return pd.DataFrame()
    for keys, part in topk.groupby(["window", "heldout_module", "feature_set", "group_column", "k"]):
        window, heldout_module, feature_set, group_column, k = keys
        row = {
            "window": int(window),
            "heldout_module": heldout_module,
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


def aggregate_lomo_window_summary(overall: pd.DataFrame, topk_gaps: pd.DataFrame) -> pd.DataFrame:
    rows = []
    if not overall.empty:
        for keys, part in overall.groupby(["window", "feature_set"]):
            window, feature_set = keys
            rows.append(
                {
                    "table": "overall",
                    "window": int(window),
                    "feature_set": feature_set,
                    "group_column": "",
                    "k": "",
                    "metric": "auc",
                    "mean": float(part["auc"].mean()),
                    "min": float(part["auc"].min()),
                    "max": float(part["auc"].max()),
                    "n_modules": int(part["heldout_module"].nunique()),
                    "n_modules_ge_075": int((part["auc"] >= 0.75).sum()),
                    "n_modules_ge_080": int((part["auc"] >= 0.80).sum()),
                }
            )
    if not topk_gaps.empty:
        metric_cols = [col for col in topk_gaps.columns if col.endswith("_gap")]
        for keys, part in topk_gaps.groupby(["window", "feature_set", "group_column", "k"]):
            window, feature_set, group_column, k = keys
            for metric_col in metric_cols:
                values = part[metric_col].dropna()
                if values.empty:
                    continue
                rows.append(
                    {
                        "table": "topk_gap",
                        "window": int(window),
                        "feature_set": feature_set,
                        "group_column": group_column,
                        "k": float(k),
                        "metric": metric_col,
                        "mean": float(values.mean()),
                        "min": float(values.min()),
                        "max": float(values.max()),
                        "n_modules": int(len(values)),
                        "n_modules_ge_010": int((values >= 0.10).sum()),
                        "n_modules_ge_015": int((values >= 0.15).sum()),
                    }
                )
    return pd.DataFrame(rows)


def lomo_window_contribution_signal(summary: pd.DataFrame) -> str:
    if summary.empty:
        return "none"
    auc = summary[(summary["table"] == "overall") & (summary["metric"] == "auc")]
    support = summary[
        (summary["table"] == "topk_gap")
        & (summary["metric"] == "support_recall_gap")
        & (summary["group_column"] == "highest_education")
    ]
    if auc.empty or support.empty:
        return "none"
    if float(auc["min"].min()) >= 0.75 and int(support["n_modules_ge_010"].max()) >= 5:
        return "medium"
    if float(support["mean"].max()) >= 0.10:
        return "weak"
    return "none"


def main() -> None:
    args = parse_args()
    ensure_project_dirs(ROOT)
    tag = args.tag or datetime.now().strftime("%Y%m%d_%H%M%S")
    exp_id = f"exp_08_lomo_window_robustness_{tag}"
    label_col = label_column(args.label)

    overall_rows = []
    topk_rows = []
    for window in args.windows:
        df = build_for_window(ROOT / args.data_dir, window)
        if args.max_rows and args.max_rows < len(df):
            df = df.sample(args.max_rows, random_state=args.seed).reset_index(drop=True)
        feature_sets = make_feature_sets(df)
        for heldout_module, train_idx, test_idx in leave_one_module_out_splits(df):
            train = df.loc[train_idx].copy()
            test = df.loc[test_idx].copy()
            for feature_set in args.feature_sets:
                _model, y_score, y_pred, threshold = fit_predict_binary(
                    train,
                    test,
                    feature_sets[feature_set],
                    label_col,
                    model_name=args.model,
                    seed=args.seed,
                )
                pred = prediction_frame(test, label_col, y_score, y_pred)
                overall, _subgroup, _gaps = audit_predictions(pred, min_group_size=args.min_group_size)
                if not overall.empty:
                    overall.insert(0, "test_rows", len(test))
                    overall.insert(0, "train_rows", len(train))
                    overall.insert(0, "threshold", threshold)
                    overall.insert(0, "model", args.model)
                    overall.insert(0, "feature_set", feature_set)
                    overall.insert(0, "heldout_module", heldout_module)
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
                    metrics.insert(0, "heldout_module", heldout_module)
                    metrics.insert(0, "label", args.label)
                    metrics.insert(0, "window", window)
                    topk_rows.append(metrics)

    overall_df = pd.concat(overall_rows, ignore_index=True) if overall_rows else pd.DataFrame()
    topk_df = pd.concat(topk_rows, ignore_index=True) if topk_rows else pd.DataFrame()
    topk_gaps = lomo_window_topk_gap_rows(topk_df)
    summary = aggregate_lomo_window_summary(overall_df, topk_gaps)

    overall_path = ROOT / "results" / "tables" / f"{exp_id}_overall.csv"
    topk_path = ROOT / "results" / "tables" / f"{exp_id}_topk.csv"
    topk_gaps_path = ROOT / "results" / "tables" / f"{exp_id}_topk_gaps.csv"
    summary_path = ROOT / "results" / "tables" / f"{exp_id}_summary.csv"
    write_csv(overall_df, overall_path)
    write_csv(topk_df, topk_path)
    write_csv(topk_gaps, topk_gaps_path)
    write_csv(summary, summary_path)

    report_path = ROOT / "docs" / "experiments" / "exp_08_lomo_window_robustness.md"
    report_path.write_text(
        f"""# EXP-08 LOMO Window Robustness

## Purpose
Test whether early-warning timing evidence also survives leave-one-module-out deployment. This is stricter than seed-only window robustness because it asks whether a model trained on other modules works for a held-out module at each early-warning window.

## Configuration
- Label: `{args.label}`
- Model: `{args.model}`
- Feature sets: `{', '.join(args.feature_sets)}`
- Windows: `{args.windows}`
- Group columns: `{', '.join(args.group_columns)}`
- k values: `{args.k_values}`
- Minimum group size: `{args.min_group_size}`

## Outputs
- `{overall_path.relative_to(ROOT)}`
- `{topk_path.relative_to(ROOT)}`
- `{topk_gaps_path.relative_to(ROOT)}`
- `{summary_path.relative_to(ROOT)}`

## Interpretation Rule
If day-30 or day-60 performance is usable for most held-out modules but fails for one or more modules, the paper should call this a deployment boundary. Strong evidence requires both predictive usability and support-recall gaps to remain broad across held-out modules.
""",
        encoding="utf-8",
    )

    append_registry(
        ROOT / "docs" / "experiments" / "experiment_registry.md",
        exp_id,
        "deployment-boundary audit",
        "complete",
        lomo_window_contribution_signal(summary),
        [
            str(summary_path.relative_to(ROOT)),
            str(report_path.relative_to(ROOT)),
        ],
        "Leave-one-module-out timing-window robustness generated; use as deployment-boundary evidence.",
    )


if __name__ == "__main__":
    main()
