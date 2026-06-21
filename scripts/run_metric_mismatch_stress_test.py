#!/usr/bin/env python3
"""Compare standard subgroup fairness gaps with top-k support-list gaps."""

from __future__ import annotations

import argparse
from datetime import datetime
import sys
from pathlib import Path
from typing import Any, Mapping

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data import ensure_project_dirs, write_csv
from src.fairness import audit_predictions, prediction_frame
from src.features import build_student_course_dataset, label_column, make_feature_sets
from src.models import fit_predict_binary
from src.registry import append_registry
from src.simulation import topk_intervention_metrics


STANDARD_GAP_METRICS = ["auc", "fnr", "fpr", "calibration_gap"]
INTERVENTION_GAP_METRICS = ["support_recall", "false_alarm_burden", "resource_share", "selected_rate"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default="OULAD")
    parser.add_argument("--labels", nargs="+", default=["unsuccessful", "withdrawal", "fail_only"])
    parser.add_argument("--model", default="hgb")
    parser.add_argument("--feature-sets", nargs="+", default=["full", "sensitive_removed"])
    parser.add_argument("--windows", nargs="+", type=int, default=[30, 60])
    parser.add_argument("--group-column", default="highest_education")
    parser.add_argument("--k-values", nargs="+", type=float, default=[0.05, 0.10, 0.20, 0.30])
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


def _metric_gap_map(gaps: pd.DataFrame) -> dict[str, Any]:
    out: dict[str, Any] = {}
    if gaps.empty:
        for metric in STANDARD_GAP_METRICS:
            out[f"standard_{metric}_gap"] = float("nan")
            out[f"standard_{metric}_max_group"] = ""
            out[f"standard_{metric}_min_group"] = ""
        return out
    indexed = gaps.set_index("metric")
    for metric in STANDARD_GAP_METRICS:
        if metric not in indexed.index:
            out[f"standard_{metric}_gap"] = float("nan")
            out[f"standard_{metric}_max_group"] = ""
            out[f"standard_{metric}_min_group"] = ""
            continue
        row = indexed.loc[metric]
        out[f"standard_{metric}_gap"] = float(row["gap"])
        out[f"standard_{metric}_max_group"] = str(row["max_group"])
        out[f"standard_{metric}_min_group"] = str(row["min_group"])
    return out


def _topk_gap_map(topk: pd.DataFrame) -> dict[str, Any]:
    out: dict[str, Any] = {}
    if topk.empty:
        for metric in INTERVENTION_GAP_METRICS:
            out[f"{metric}_gap"] = float("nan")
            out[f"{metric}_max_group"] = ""
            out[f"{metric}_min_group"] = ""
        return out
    for metric in INTERVENTION_GAP_METRICS:
        if metric not in topk.columns:
            continue
        values = topk[metric].dropna()
        if values.empty:
            out[f"{metric}_gap"] = float("nan")
            out[f"{metric}_max_group"] = ""
            out[f"{metric}_min_group"] = ""
            continue
        out[f"{metric}_gap"] = float(values.max() - values.min())
        out[f"{metric}_max_group"] = str(topk.loc[values.idxmax(), "group"])
        out[f"{metric}_min_group"] = str(topk.loc[values.idxmin(), "group"])
    return out


def _max_abs(values: list[float]) -> float:
    clean = [abs(float(v)) for v in values if pd.notna(v)]
    return max(clean) if clean else float("nan")


def _standard_gap_value(standard_gaps: Mapping[str, Any], metric: str) -> float:
    """Read either compact metric keys or output-table prefixed gap keys."""
    if metric in standard_gaps:
        return float(standard_gaps.get(metric, float("nan")))
    return float(standard_gaps.get(f"standard_{metric}_gap", float("nan")))


def metric_mismatch_row(
    overall: Mapping[str, Any],
    standard_gaps: Mapping[str, Any],
    intervention_gaps: Mapping[str, Any],
    *,
    standard_small_threshold: float = 0.05,
    standard_high_threshold: float = 0.10,
    support_high_threshold: float = 0.10,
    auc_usable_threshold: float = 0.75,
) -> dict[str, Any]:
    """Return mismatch flags for one model/deployment/top-k setting."""
    standard_gap_values = [_standard_gap_value(standard_gaps, metric) for metric in STANDARD_GAP_METRICS]
    max_standard_gap = _max_abs(standard_gap_values)
    support_gap = float(intervention_gaps.get("support_recall_gap", float("nan")))
    false_alarm_gap = float(intervention_gaps.get("false_alarm_burden_gap", float("nan")))
    auc = float(overall.get("auc", float("nan")))

    overall_auc_usable = bool(pd.notna(auc) and auc >= auc_usable_threshold)
    standard_gaps_small = bool(pd.notna(max_standard_gap) and max_standard_gap <= standard_small_threshold)
    standard_gap_high = bool(pd.notna(max_standard_gap) and max_standard_gap >= standard_high_threshold)
    support_gap_high = bool(pd.notna(support_gap) and support_gap >= support_high_threshold)

    return {
        "overall_auc": auc,
        "overall_abs_calibration_gap": float(overall.get("abs_calibration_gap", float("nan"))),
        "max_standard_gap": max_standard_gap,
        "support_recall_gap": support_gap,
        "false_alarm_burden_gap": false_alarm_gap,
        "overall_auc_usable": overall_auc_usable,
        "standard_gaps_small": standard_gaps_small,
        "standard_gap_high": standard_gap_high,
        "support_gap_high": support_gap_high,
        "support_gap_hidden_by_standard_metrics": bool(overall_auc_usable and standard_gaps_small and support_gap_high),
        "prediction_unusable_support_gap_boundary": bool((not overall_auc_usable) and support_gap_high),
        "standard_alarm_without_support_gap": bool(standard_gap_high and not support_gap_high),
    }


def metric_mismatch_strength_rows(rows: pd.DataFrame) -> pd.DataFrame:
    """Rate whether metric mismatch is a contribution candidate or only a boundary."""
    if rows.empty:
        return pd.DataFrame(
            [
                {
                    "candidate_claim": "metric_mismatch_support_hidden",
                    "rating": "Reject",
                    "evidence": "rows_empty",
                    "next_action": "Generate same-setting standard and intervention fairness rows.",
                }
            ]
        )

    n = len(rows)
    hidden = int(rows["support_gap_hidden_by_standard_metrics"].sum())
    prediction_boundary = int(rows["prediction_unusable_support_gap_boundary"].sum())
    support_high = int(rows["support_gap_high"].sum())
    usable = int(rows["overall_auc_usable"].sum())

    hidden_rating = "Strong" if hidden >= max(4, int(0.25 * n)) else "Medium" if hidden > 0 else "Weak"
    boundary_rating = "Strong" if prediction_boundary >= max(4, int(0.25 * n)) else "Medium" if prediction_boundary > 0 else "Weak"

    return pd.DataFrame(
        [
            {
                "candidate_claim": "metric_mismatch_support_hidden",
                "rating": hidden_rating,
                "evidence": f"support_hidden={hidden}/{n}; support_gap_high={support_high}/{n}; auc_usable={usable}/{n}",
                "next_action": "Use as main metric-mismatch evidence only if hidden rows recur across labels/windows/modules.",
            },
            {
                "candidate_claim": "metric_mismatch_prediction_boundary",
                "rating": boundary_rating,
                "evidence": f"prediction_boundary={prediction_boundary}/{n}; support_gap_high={support_high}/{n}; auc_usable={usable}/{n}",
                "next_action": "Treat as a label/deployment boundary: large support gaps do not rescue a weak prediction target.",
            },
        ]
    )


def contribution_signal(strength: pd.DataFrame) -> str:
    if strength.empty:
        return "none"
    ratings = set(strength["rating"].astype(str))
    if "Strong" in ratings:
        return "strong metric boundary"
    if "Medium" in ratings:
        return "medium metric boundary"
    if "Weak" in ratings:
        return "weak metric boundary"
    return "none"


def main() -> None:
    args = parse_args()
    ensure_project_dirs(ROOT)
    tag = args.tag or datetime.now().strftime("%Y%m%d_%H%M%S")
    exp_id = f"exp_11_metric_mismatch_stress_test_{tag}"

    overall_rows: list[pd.DataFrame] = []
    standard_gap_rows: list[pd.DataFrame] = []
    topk_rows: list[pd.DataFrame] = []
    mismatch_rows: list[dict[str, Any]] = []

    from src.splits import leave_one_module_out_splits

    for window in args.windows:
        df = build_for_window(ROOT / args.data_dir, window)
        if args.max_rows and args.max_rows < len(df):
            df = df.sample(args.max_rows, random_state=args.seed).reset_index(drop=True)
        feature_sets = make_feature_sets(df)
        splits = list(leave_one_module_out_splits(df))
        for label in args.labels:
            label_col = label_column(label)
            for heldout_module, train_idx, test_idx in splits:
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
                    overall, subgroup, standard_gaps = audit_predictions(
                        pred,
                        group_cols=[args.group_column],
                        min_group_size=args.min_group_size,
                    )
                    if not overall.empty:
                        overall = overall.copy()
                        overall["abs_calibration_gap"] = abs(float(pred["risk_score"].mean() - pred["y_true"].mean()))
                        overall.insert(0, "threshold", threshold)
                        overall.insert(0, "group_column", args.group_column)
                        overall.insert(0, "model", args.model)
                        overall.insert(0, "feature_set", feature_set)
                        overall.insert(0, "heldout_module", heldout_module)
                        overall.insert(0, "label", label)
                        overall.insert(0, "window", window)
                        overall_rows.append(overall)
                    if not standard_gaps.empty:
                        standard_gaps = standard_gaps.copy()
                        standard_gaps.insert(0, "threshold", threshold)
                        standard_gaps.insert(0, "model", args.model)
                        standard_gaps.insert(0, "feature_set", feature_set)
                        standard_gaps.insert(0, "heldout_module", heldout_module)
                        standard_gaps.insert(0, "label", label)
                        standard_gaps.insert(0, "window", window)
                        standard_gap_rows.append(standard_gaps)

                    overall_map = overall.iloc[0].to_dict() if not overall.empty else {}
                    standard_map = _metric_gap_map(standard_gaps)
                    for k in args.k_values:
                        topk = topk_intervention_metrics(
                            pred,
                            score_col="risk_score",
                            outcome_col="y_true",
                            group_col=args.group_column,
                            k_values=[k],
                            min_group_size=args.min_group_size,
                        )
                        if not topk.empty:
                            topk_out = topk.copy()
                            topk_out.insert(0, "threshold", threshold)
                            topk_out.insert(0, "group_column", args.group_column)
                            topk_out.insert(0, "model", args.model)
                            topk_out.insert(0, "feature_set", feature_set)
                            topk_out.insert(0, "heldout_module", heldout_module)
                            topk_out.insert(0, "label", label)
                            topk_out.insert(0, "window", window)
                            topk_rows.append(topk_out)
                        topk_gap_map = _topk_gap_map(topk)
                        mismatch = {
                            "window": int(window),
                            "label": label,
                            "heldout_module": heldout_module,
                            "model": args.model,
                            "feature_set": feature_set,
                            "group_column": args.group_column,
                            "k": float(k),
                        }
                        mismatch.update(standard_map)
                        mismatch.update(topk_gap_map)
                        mismatch.update(metric_mismatch_row(overall_map, standard_map, topk_gap_map))
                        mismatch_rows.append(mismatch)

    overall_df = pd.concat(overall_rows, ignore_index=True) if overall_rows else pd.DataFrame()
    standard_gap_df = pd.concat(standard_gap_rows, ignore_index=True) if standard_gap_rows else pd.DataFrame()
    topk_df = pd.concat(topk_rows, ignore_index=True) if topk_rows else pd.DataFrame()
    mismatch_df = pd.DataFrame(mismatch_rows)
    strength = metric_mismatch_strength_rows(mismatch_df)

    table_dir = ROOT / "results" / "tables"
    overall_path = table_dir / f"{exp_id}_overall.csv"
    standard_gaps_path = table_dir / f"{exp_id}_standard_gaps.csv"
    topk_path = table_dir / f"{exp_id}_topk.csv"
    mismatch_path = table_dir / f"{exp_id}_mismatch_rows.csv"
    strength_path = table_dir / f"{exp_id}_strength.csv"
    write_csv(overall_df, overall_path)
    write_csv(standard_gap_df, standard_gaps_path)
    write_csv(topk_df, topk_path)
    write_csv(mismatch_df, mismatch_path)
    write_csv(strength, strength_path)

    report_path = ROOT / "docs" / "experiments" / "exp_11_metric_mismatch_stress_test.md"
    report_path.write_text(
        "\n".join(
            [
                "# EXP-11 Metric Mismatch Stress Test",
                "",
                "## Purpose",
                "Compare standard subgroup fairness metrics with education-facing top-k support-list consequences under the same leave-one-module-out label/window settings.",
                "",
                "## Configuration",
                f"- Labels: `{', '.join(args.labels)}`",
                f"- Model: `{args.model}`",
                f"- Feature sets: `{', '.join(args.feature_sets)}`",
                f"- Windows: `{args.windows}`",
                f"- Group column: `{args.group_column}`",
                f"- k values: `{args.k_values}`",
                f"- Minimum group size: `{args.min_group_size}`",
                "",
                "## Outputs",
                f"- `{overall_path.relative_to(ROOT)}`",
                f"- `{standard_gaps_path.relative_to(ROOT)}`",
                f"- `{topk_path.relative_to(ROOT)}`",
                f"- `{mismatch_path.relative_to(ROOT)}`",
                f"- `{strength_path.relative_to(ROOT)}`",
                "",
                "## Interpretation Rule",
                "A strong metric-mismatch claim requires repeated settings where overall prediction is usable, standard subgroup gaps are small, but top-k support-recall gaps are at least 10pp. Rows with large support gaps but AUC below 0.75 are boundary evidence, not a strong intervention-fairness claim.",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    append_registry(
        ROOT / "docs" / "experiments" / "experiment_registry.md",
        exp_id,
        "metric-comparison audit",
        "complete",
        contribution_signal(strength),
        [
            str(mismatch_path.relative_to(ROOT)),
            str(strength_path.relative_to(ROOT)),
            str(report_path.relative_to(ROOT)),
        ],
        "Same-setting standard fairness versus top-k support consequence stress test generated before any formal reporting.",
    )

    print(f"Wrote {mismatch_path.relative_to(ROOT)}")
    print(f"Wrote {strength_path.relative_to(ROOT)}")
    print(f"Wrote {report_path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
