#!/usr/bin/env python3
"""Run calibration follow-up for day-30 leave-one-module-out deployment rows."""

from __future__ import annotations

import argparse
import math
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data import ensure_project_dirs, write_csv
from src.features import build_student_course_dataset, label_column, make_feature_sets
from src.metrics import binary_classification_metrics, threshold_by_prevalence
from src.models import build_classifier, build_preprocessor
from src.registry import append_registry
from src.simulation import topk_intervention_metrics
from src.splits import leave_one_module_out_splits, student_group_split


CALIBRATION_METHODS = ["uncalibrated", "sigmoid", "isotonic"]
INTERVENTION_GAP_METRICS = ["support_recall", "false_alarm_burden", "resource_share", "selected_rate"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default="OULAD")
    parser.add_argument("--label", default="unsuccessful", choices=["unsuccessful", "withdrawal", "fail_only"])
    parser.add_argument("--model", default="hgb")
    parser.add_argument("--feature-sets", nargs="+", default=["full", "sensitive_removed"])
    parser.add_argument("--windows", nargs="+", type=int, default=[30])
    parser.add_argument("--group-column", default="highest_education")
    parser.add_argument("--k-values", nargs="+", type=float, default=[0.10])
    parser.add_argument("--methods", nargs="+", default=CALIBRATION_METHODS, choices=CALIBRATION_METHODS)
    parser.add_argument("--calibration-size", type=float, default=0.20)
    parser.add_argument("--min-group-size", type=int, default=80)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-rows", type=int, default=0)
    parser.add_argument("--tag", default="full_v1")
    return parser.parse_args()


def build_for_window(data_dir: Path, window: int) -> pd.DataFrame:
    assessment_windows = [] if window == 0 else [window]
    return build_student_course_dataset(
        data_dir,
        vle_windows=[window],
        assessment_windows=assessment_windows,
    )


def calibrate_scores(
    calibration_scores: np.ndarray,
    calibration_y: np.ndarray,
    test_scores: np.ndarray,
    *,
    method: str,
) -> np.ndarray:
    """Map raw model scores to calibrated probabilities without using test labels."""
    calibration_scores = np.asarray(calibration_scores, dtype=float)
    calibration_y = np.asarray(calibration_y, dtype=int)
    test_scores = np.asarray(test_scores, dtype=float)
    if method == "uncalibrated":
        return test_scores.copy()
    if len(np.unique(calibration_y)) < 2:
        return test_scores.copy()
    if method == "sigmoid":
        model = LogisticRegression(solver="lbfgs")
        model.fit(calibration_scores.reshape(-1, 1), calibration_y)
        return np.clip(model.predict_proba(test_scores.reshape(-1, 1))[:, 1], 0.0, 1.0)
    if method == "isotonic":
        model = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
        model.fit(calibration_scores, calibration_y)
        return np.clip(model.predict(test_scores), 0.0, 1.0)
    raise KeyError(f"Unknown calibration method: {method}")


def topk_gap_summary(topk: pd.DataFrame) -> dict[str, Any]:
    """Summarize max-min gaps in top-k intervention metrics for one result row."""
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


def calibration_delta_rows(results: pd.DataFrame, *, consequence_tolerance: float = 0.005) -> pd.DataFrame:
    """Compare calibrated methods against the uncalibrated row for each deployment setting."""
    if results.empty:
        return pd.DataFrame()
    group_cols = [
        col
        for col in ["window", "heldout_module", "label", "model", "feature_set", "group_column", "k"]
        if col in results.columns
    ]
    rows: list[dict[str, Any]] = []
    for keys, part in results.groupby(group_cols, dropna=False):
        if not isinstance(keys, tuple):
            keys = (keys,)
        base_rows = part[part["calibration_method"] == "uncalibrated"]
        if base_rows.empty:
            continue
        base = base_rows.iloc[0]
        for _, row in part[part["calibration_method"] != "uncalibrated"].iterrows():
            output = {col: value for col, value in zip(group_cols, keys)}
            output["calibration_method"] = row["calibration_method"]
            output["brier_delta"] = float(row["brier"] - base["brier"])
            output["abs_calibration_gap_delta"] = float(row["abs_calibration_gap"] - base["abs_calibration_gap"])
            for metric in ["support_recall_gap", "false_alarm_burden_gap", "resource_share_gap", "selected_rate_gap"]:
                if metric in row and metric in base:
                    output[f"{metric}_delta"] = float(row[metric] - base[metric])
            consequence_deltas = [
                abs(output[col])
                for col in [
                    "support_recall_gap_delta",
                    "false_alarm_burden_gap_delta",
                    "resource_share_gap_delta",
                    "selected_rate_gap_delta",
                ]
                if col in output and not pd.isna(output[col])
            ]
            probability_improved = bool(output["brier_delta"] < 0 and output["abs_calibration_gap_delta"] < 0)
            support_changed = bool(consequence_deltas and max(consequence_deltas) >= consequence_tolerance)
            output["probability_calibration_improved"] = probability_improved
            output["support_consequence_changed"] = support_changed
            if probability_improved and support_changed:
                output["change_type"] = "calibration_and_support"
            elif probability_improved:
                output["change_type"] = "calibration_only"
            elif support_changed:
                output["change_type"] = "support_changed_without_calibration_gain"
            else:
                output["change_type"] = "no_material_change"
            rows.append(output)
    return pd.DataFrame(rows)


def calibration_strength_rows(results: pd.DataFrame, deltas: pd.DataFrame) -> pd.DataFrame:
    """Rate whether calibration is a probability-only fix or changes intervention consequences."""
    rows: list[dict[str, str]] = []
    if results.empty:
        return pd.DataFrame(
            [
                {
                    "candidate_claim": "calibration_followup",
                    "rating": "Reject",
                    "evidence": "results_empty",
                    "next_action": "Regenerate calibration follow-up before using calibration as evidence.",
                }
            ]
        )

    n_settings = int(len(results[results["calibration_method"] == "uncalibrated"]))
    high_uncal = results[
        (results["calibration_method"] == "uncalibrated") & (results["abs_calibration_gap"] > 0.05)
    ]
    if deltas.empty:
        improved = pd.DataFrame()
        support_changed = pd.DataFrame()
        support_repair = pd.DataFrame()
    else:
        improved = deltas[deltas["probability_calibration_improved"] == True]
        support_changed = deltas[deltas["support_consequence_changed"] == True]
        support_repair = deltas[
            (deltas["probability_calibration_improved"] == True) & (deltas["support_consequence_changed"] == True)
        ]

    rows.append(
        {
            "candidate_claim": "day30_lomo_calibration_drift",
            "rating": "Strong" if len(high_uncal) / max(n_settings, 1) >= 0.75 else "Medium" if len(high_uncal) else "Weak",
            "evidence": f"uncalibrated_abs_calibration_gap_gt_05={len(high_uncal)}/{n_settings}",
            "next_action": "Keep calibration drift as deployment-boundary evidence if it remains after calibration tests.",
        }
    )
    rows.append(
        {
            "candidate_claim": "calibration_probability_repair",
            "rating": "Strong"
            if not deltas.empty and len(improved) / len(deltas) >= 0.75
            else "Medium"
            if len(improved)
            else "Weak",
            "evidence": f"probability_improved={len(improved)}/{len(deltas)}",
            "next_action": "If probability improves but support lists do not, do not claim intervention fairness is repaired.",
        }
    )
    rows.append(
        {
            "candidate_claim": "calibration_changes_support_consequences",
            "rating": "Strong"
            if not deltas.empty and len(support_changed) / len(deltas) >= 0.75
            else "Medium"
            if len(support_changed)
            else "Weak",
            "evidence": f"support_consequence_changed={len(support_changed)}/{len(deltas)}",
            "next_action": "Treat as descriptive unless the changes also coincide with probability-calibration repair.",
        }
    )
    rows.append(
        {
            "candidate_claim": "calibration_support_repair",
            "rating": "Strong"
            if not deltas.empty and len(support_repair) / len(deltas) >= 0.50
            else "Medium"
            if not deltas.empty and len(support_repair) / len(deltas) >= 0.33
            else "Weak",
            "evidence": f"support_changed_with_probability_improvement={len(support_repair)}/{len(deltas)}",
            "next_action": "Only move to policy simulation if this reaches Medium or Strong; sparse repairs remain boundary evidence.",
        }
    )
    return pd.DataFrame(rows)


def fit_base_model(
    train: pd.DataFrame,
    *,
    features: list[str],
    label_col: str,
    model_name: str,
    seed: int,
) -> Pipeline:
    x_train = train[features].copy()
    y_train = train[label_col].astype(int).to_numpy()
    model = Pipeline(
        [
            ("preprocessor", build_preprocessor(x_train)),
            ("classifier", build_classifier(model_name, seed)),
        ]
    )
    model.fit(x_train, y_train)
    return model


def result_rows_for_split(
    train: pd.DataFrame,
    test: pd.DataFrame,
    *,
    features: list[str],
    label_col: str,
    label: str,
    model_name: str,
    feature_set: str,
    heldout_module: str,
    window: int,
    group_column: str,
    k_values: list[float],
    methods: list[str],
    calibration_size: float,
    min_group_size: int,
    seed: int,
) -> list[dict[str, Any]]:
    """Fit one train/calibration/test split and return calibration comparison rows."""
    base_idx, calibration_idx = student_group_split(train, test_size=calibration_size, seed=seed)
    base_train = train.loc[base_idx].copy()
    calibration = train.loc[calibration_idx].copy()
    model = fit_base_model(base_train, features=features, label_col=label_col, model_name=model_name, seed=seed)
    calibration_scores = model.predict_proba(calibration[features].copy())[:, 1]
    calibration_y = calibration[label_col].astype(int).to_numpy()
    test_raw_scores = model.predict_proba(test[features].copy())[:, 1]
    test_y = test[label_col].astype(int).to_numpy()
    train_prevalence = float(train[label_col].mean())

    rows: list[dict[str, Any]] = []
    for method in methods:
        y_score = calibrate_scores(calibration_scores, calibration_y, test_raw_scores, method=method)
        threshold = threshold_by_prevalence(y_score, train_prevalence)
        y_pred = (y_score >= threshold).astype(int)
        metrics = binary_classification_metrics(test_y, y_score, y_pred)
        pred = test.copy()
        pred["y_true"] = test_y
        pred["risk_score"] = y_score
        for k in k_values:
            topk = topk_intervention_metrics(
                pred,
                score_col="risk_score",
                outcome_col="y_true",
                group_col=group_column,
                k_values=[k],
                min_group_size=min_group_size,
            )
            row: dict[str, Any] = {
                "window": int(window),
                "heldout_module": heldout_module,
                "label": label,
                "model": model_name,
                "feature_set": feature_set,
                "calibration_method": method,
                "group_column": group_column,
                "k": float(k),
                "base_train_rows": int(len(base_train)),
                "calibration_rows": int(len(calibration)),
                "test_rows": int(len(test)),
                "train_prevalence": train_prevalence,
                "calibration_prevalence": float(calibration_y.mean()) if len(calibration_y) else float("nan"),
                "test_prevalence": float(test_y.mean()) if len(test_y) else float("nan"),
                "threshold": float(threshold),
                "mean_score": float(np.mean(y_score)) if len(y_score) else float("nan"),
                "calibration_gap": float(np.mean(y_score) - np.mean(test_y)) if len(test_y) else float("nan"),
                "abs_calibration_gap": abs(float(np.mean(y_score) - np.mean(test_y))) if len(test_y) else float("nan"),
            }
            for metric, value in metrics.items():
                row[metric] = value
            row.update(topk_gap_summary(topk))
            rows.append(row)
    return rows


def markdown_table(df: pd.DataFrame, max_rows: int | None = None) -> str:
    if df.empty:
        return "_No rows._"
    show = df.head(max_rows) if max_rows else df
    columns = list(show.columns)
    lines = [
        "| " + " | ".join(columns) + " |",
        "| " + " | ".join(["---"] * len(columns)) + " |",
    ]
    for _, row in show.iterrows():
        values = []
        for col in columns:
            value = row[col]
            if isinstance(value, float):
                value = f"{value:.3f}" if pd.notna(value) else ""
            values.append(str(value).replace("|", "/"))
        lines.append("| " + " | ".join(values) + " |")
    return "\n".join(lines)


def main() -> None:
    args = parse_args()
    ensure_project_dirs(ROOT)
    tag = args.tag or datetime.now().strftime("%Y%m%d_%H%M%S")
    exp_id = f"exp_10_calibration_followup_{tag}_d{'_'.join(str(w) for w in args.windows)}"
    label_col = label_column(args.label)

    all_rows: list[dict[str, Any]] = []
    for window in args.windows:
        df = build_for_window(ROOT / args.data_dir, window)
        if args.max_rows and args.max_rows < len(df):
            df = df.sample(args.max_rows, random_state=args.seed).reset_index(drop=True)
        feature_sets = make_feature_sets(df)
        for heldout_module, train_idx, test_idx in leave_one_module_out_splits(df):
            train = df.loc[train_idx].copy()
            test = df.loc[test_idx].copy()
            for feature_set in args.feature_sets:
                all_rows.extend(
                    result_rows_for_split(
                        train,
                        test,
                        features=feature_sets[feature_set],
                        label_col=label_col,
                        label=args.label,
                        model_name=args.model,
                        feature_set=feature_set,
                        heldout_module=heldout_module,
                        window=window,
                        group_column=args.group_column,
                        k_values=args.k_values,
                        methods=args.methods,
                        calibration_size=args.calibration_size,
                        min_group_size=args.min_group_size,
                        seed=args.seed,
                    )
                )

    results = pd.DataFrame(all_rows)
    deltas = calibration_delta_rows(results)
    strength = calibration_strength_rows(results, deltas)

    results_path = ROOT / "results" / "tables" / f"{exp_id}_results.csv"
    deltas_path = ROOT / "results" / "tables" / f"{exp_id}_deltas.csv"
    strength_path = ROOT / "results" / "tables" / f"{exp_id}_strength.csv"
    report_path = ROOT / "docs" / "experiments" / "exp_10_calibration_followup.md"
    strength_md_path = ROOT / "docs" / "evidence" / "experimental_strength_matrix.md"

    write_csv(results, results_path)
    write_csv(deltas, deltas_path)
    write_csv(strength, strength_path)

    report_path.write_text(
        "\n".join(
            [
                "# EXP-10 Calibration Follow-up",
                "",
                "## Purpose",
                "Test whether day-30 leave-one-module-out calibration drift is only a probability-calibration problem or also changes top-k support-list consequences.",
                "",
                "## Configuration",
                f"- Label: `{args.label}`",
                f"- Model: `{args.model}`",
                f"- Feature sets: `{', '.join(args.feature_sets)}`",
                f"- Windows: `{args.windows}`",
                f"- Calibration methods: `{', '.join(args.methods)}`",
                f"- Calibration split: student-group split inside training modules, size `{args.calibration_size}`",
                f"- Group column: `{args.group_column}`",
                f"- k values: `{args.k_values}`",
                f"- Minimum group size: `{args.min_group_size}`",
                "",
                "## Outputs",
                f"- `{results_path.relative_to(ROOT)}`",
                f"- `{deltas_path.relative_to(ROOT)}`",
                f"- `{strength_path.relative_to(ROOT)}`",
                "",
                "## Strength",
                markdown_table(strength),
                "",
                "## Interpretation Rule",
                "- If calibrated methods reduce Brier/calibration gap but leave support-recall, false-alarm burden, and resource-share gaps materially unchanged, calibration is a probability-quality repair, not an intervention-fairness repair.",
                "- If support-list consequences change materially, the next experiment should test whether policy simulation can improve support allocation without hiding subgroup harm.",
                "- This experiment uses no held-out module labels for fitting calibration mappings.",
                "",
            ]
        ),
        encoding="utf-8",
    )

    existing_strength = strength_md_path.read_text(encoding="utf-8") if strength_md_path.exists() else "# Experimental Strength Matrix\n"
    if "## Latest module-diagnostics audit Calibration Follow-up" in existing_strength:
        existing_strength = existing_strength.split("## Latest module-diagnostics audit Calibration Follow-up")[0].rstrip() + "\n"
    strength_md_path.write_text(
        existing_strength
        + "\n## Latest module-diagnostics audit Calibration Follow-up\n"
        + markdown_table(strength)
        + "\n\n## Calibration Decision\n"
        + "Use calibration results to decide whether calibration drift is a probability-only boundary or a lever for changing support-list consequences. Do not claim intervention fairness is repaired unless support consequences materially improve.\n",
        encoding="utf-8",
    )

    signal = "calibration boundary"
    if not strength.empty:
        support_row = strength[strength["candidate_claim"] == "calibration_support_repair"]
        if not support_row.empty and support_row.iloc[0]["rating"] in {"Strong", "Medium"}:
            signal = "calibration support-repair"

    append_registry(
        ROOT / "docs" / "experiments" / "experiment_registry.md",
        exp_id,
        "module-diagnostics audit",
        "complete",
        signal,
        [
            str(results_path.relative_to(ROOT)),
            str(deltas_path.relative_to(ROOT)),
            str(strength_path.relative_to(ROOT)),
            str(report_path.relative_to(ROOT)),
            str(strength_md_path.relative_to(ROOT)),
        ],
        "Calibration follow-up tests whether day-30 leave-one-module-out calibration repair changes support-list consequences.",
    )

    print(f"Wrote {results_path.relative_to(ROOT)}")
    print(f"Wrote {deltas_path.relative_to(ROOT)}")
    print(f"Wrote {strength_path.relative_to(ROOT)}")
    print(f"Wrote {report_path.relative_to(ROOT)}")
    print(f"Wrote {strength_md_path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
