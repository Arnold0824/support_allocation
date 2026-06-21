#!/usr/bin/env python3
"""Diagnose module-level heterogeneity behind LOMO intervention-fairness results."""

from __future__ import annotations

import argparse
from datetime import datetime
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data import KEYS, add_outcome_labels, ensure_project_dirs, load_oulad_tables, write_csv
from src.features import build_student_course_dataset, label_column, make_feature_sets, prior_education_bucket
from src.metrics import binary_classification_metrics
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
    parser.add_argument("--windows", nargs="+", type=int, default=[0, 30, 60, 90])
    parser.add_argument("--group-column", default="highest_education")
    parser.add_argument("--k", type=float, default=0.10)
    parser.add_argument("--min-group-size", type=int, default=80)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-rows", type=int, default=0)
    parser.add_argument("--tag", default="full_v1")
    return parser.parse_args()


def _mean_or_nan(values: pd.Series) -> float:
    return float(values.mean()) if len(values) else float("nan")


def _ratio_or_nan(numerator: float, denominator: float) -> float:
    if denominator == 0 or math.isnan(denominator):
        return float("nan")
    return float(numerator / denominator)


def module_profile_rows(
    student_info: pd.DataFrame,
    student_vle: pd.DataFrame,
    assessments: pd.DataFrame,
    window: int,
) -> pd.DataFrame:
    """Return raw-data context rows for each OULAD module at one early-warning window."""
    info = student_info.copy()
    if "y_unsuccessful" not in info.columns:
        info = add_outcome_labels(info)
    info["prior_education_bucket"] = info["highest_education"].map(prior_education_bucket)

    vle_cutoff = student_vle[student_vle["date"] <= window].copy()
    if vle_cutoff.empty:
        vle_by_student = pd.DataFrame(columns=KEYS + ["vle_clicks", "vle_active_days", "vle_resources"])
    else:
        vle_by_student = (
            vle_cutoff.groupby(KEYS)
            .agg(vle_clicks=("sum_click", "sum"), vle_active_days=("date", "nunique"), vle_resources=("id_site", "nunique"))
            .reset_index()
        )

    rows: list[dict[str, Any]] = []
    for module, part in info.groupby("code_module", dropna=False):
        module = str(module)
        student_keys = part[KEYS].drop_duplicates()
        vle_part = student_keys.merge(vle_by_student, on=KEYS, how="left")
        covered = vle_part["vle_clicks"].fillna(0) > 0 if "vle_clicks" in vle_part else pd.Series(False, index=vle_part.index)

        module_assessments = assessments[assessments["code_module"] == module].copy()
        due_by_window = module_assessments[module_assessments["date"].notna() & (module_assessments["date"] <= window)]
        assessment_dates = module_assessments["date"].dropna()
        highest_counts = part["highest_education"].fillna("missing").value_counts(normalize=True)

        rows.append(
            {
                "heldout_module": module,
                "window": int(window),
                "student_rows": int(len(part)),
                "presentations": int(part["code_presentation"].nunique()),
                "unsuccessful_rate": float(part["y_unsuccessful"].mean()),
                "withdrawal_rate": float(part["y_withdrawal"].mean()) if "y_withdrawal" in part else float("nan"),
                "fail_only_rate": float(part["y_fail_only"].mean()) if "y_fail_only" in part else float("nan"),
                "prior_low_share": float((part["prior_education_bucket"] == "prior_low").mean()),
                "prior_high_share": float((part["prior_education_bucket"] == "prior_high").mean()),
                "a_level_share": float(highest_counts.get("A Level or Equivalent", 0.0)),
                "lower_than_a_level_share": float(highest_counts.get("Lower Than A Level", 0.0)),
                "he_or_pg_share": float(
                    highest_counts.get("HE Qualification", 0.0) + highest_counts.get("Post Graduate Qualification", 0.0)
                ),
                "imd_missing_share": float(part["imd_band"].isna().mean()) if "imd_band" in part else float("nan"),
                f"vle_coverage_rate_d{window}": float(covered.mean()) if len(vle_part) else float("nan"),
                f"vle_clicks_mean_d{window}": _mean_or_nan(vle_part["vle_clicks"].fillna(0)) if "vle_clicks" in vle_part else 0.0,
                f"vle_active_days_mean_d{window}": _mean_or_nan(vle_part["vle_active_days"].fillna(0))
                if "vle_active_days" in vle_part
                else 0.0,
                "total_assessments": int(len(module_assessments)),
                f"assessments_due_by_d{window}": int(len(due_by_window)),
                f"assessment_weight_due_by_d{window}": float(due_by_window["weight"].sum()) if "weight" in due_by_window else 0.0,
                "first_assessment_date": int(assessment_dates.min()) if not assessment_dates.empty else -1,
                "median_assessment_date": float(assessment_dates.median()) if not assessment_dates.empty else float("nan"),
            }
        )
    return pd.DataFrame(rows).sort_values(["heldout_module", "window"]).reset_index(drop=True)


def build_for_window(data_dir: Path, window: int) -> pd.DataFrame:
    assessment_windows = [] if window == 0 else [window]
    return build_student_course_dataset(
        data_dir,
        vle_windows=[window],
        assessment_windows=assessment_windows,
    )


def support_gap_from_topk(topk: pd.DataFrame) -> dict[str, Any]:
    if topk.empty or "support_recall" not in topk:
        return {
            "support_recall_gap_k10": float("nan"),
            "support_recall_max_group_k10": "",
            "support_recall_min_group_k10": "",
        }
    values = topk["support_recall"].dropna()
    if values.empty:
        return {
            "support_recall_gap_k10": float("nan"),
            "support_recall_max_group_k10": "",
            "support_recall_min_group_k10": "",
        }
    return {
        "support_recall_gap_k10": float(values.max() - values.min()),
        "support_recall_max_group_k10": str(topk.loc[values.idxmax(), "group"]),
        "support_recall_min_group_k10": str(topk.loc[values.idxmin(), "group"]),
    }


def _feature_mean(frame: pd.DataFrame, column: str) -> float:
    return float(frame[column].fillna(0).mean()) if column in frame.columns else float("nan")


def diagnostic_rows_for_window(
    df: pd.DataFrame,
    *,
    window: int,
    label_col: str,
    label: str,
    model_name: str,
    feature_set_names: list[str],
    group_column: str,
    k: float,
    min_group_size: int,
    seed: int,
) -> pd.DataFrame:
    """Fit LOMO models at one window and return per-module diagnostic rows."""
    feature_sets = make_feature_sets(df)
    rows: list[dict[str, Any]] = []
    click_col = f"vle_clicks_d{window}"
    active_col = f"vle_active_days_d{window}"
    ass_col = f"ass_submitted_d{window}"

    for heldout_module, train_idx, test_idx in leave_one_module_out_splits(df):
        train = df.loc[train_idx].copy()
        test = df.loc[test_idx].copy()
        for feature_set_name in feature_set_names:
            _model, y_score, y_pred, threshold = fit_predict_binary(
                train,
                test,
                feature_sets[feature_set_name],
                label_col,
                model_name=model_name,
                seed=seed,
            )
            y_true = test[label_col].astype(int).to_numpy()
            metrics = binary_classification_metrics(y_true, y_score, y_pred)
            pred = test.copy()
            pred["y_true"] = y_true
            pred["risk_score"] = y_score
            topk = topk_intervention_metrics(
                pred,
                score_col="risk_score",
                outcome_col="y_true",
                group_col=group_column,
                k_values=[k],
                min_group_size=min_group_size,
            )
            support_gap = support_gap_from_topk(topk)
            train_clicks = _feature_mean(train, click_col)
            test_clicks = _feature_mean(test, click_col)
            train_active = _feature_mean(train, active_col)
            test_active = _feature_mean(test, active_col)
            train_ass = _feature_mean(train, ass_col)
            test_ass = _feature_mean(test, ass_col)

            row = {
                "window": int(window),
                "heldout_module": heldout_module,
                "label": label,
                "feature_set": feature_set_name,
                "model": model_name,
                "train_rows": int(len(train)),
                "test_rows": int(len(test)),
                "threshold": float(threshold),
                "auc": metrics["auc"],
                "balanced_accuracy": metrics["balanced_accuracy"],
                "f1": metrics["f1"],
                "brier": metrics["brier"],
                "test_prevalence": metrics["prevalence"],
                "selected_rate": metrics["selected_rate"],
                "mean_score": float(np.mean(y_score)) if len(y_score) else float("nan"),
                "calibration_gap": float(np.mean(y_score) - np.mean(y_true)) if len(y_true) else float("nan"),
                "abs_calibration_gap": abs(float(np.mean(y_score) - np.mean(y_true))) if len(y_true) else float("nan"),
                "vle_clicks_mean_train": train_clicks,
                "vle_clicks_mean_test": test_clicks,
                "vle_clicks_test_train_ratio": _ratio_or_nan(test_clicks, train_clicks),
                "vle_active_days_mean_train": train_active,
                "vle_active_days_mean_test": test_active,
                "vle_active_days_test_train_ratio": _ratio_or_nan(test_active, train_active),
                "ass_submitted_mean_train": train_ass,
                "ass_submitted_mean_test": test_ass,
                "ass_submitted_test_train_ratio": _ratio_or_nan(test_ass, train_ass),
            }
            row.update(support_gap)
            rows.append(row)
    return pd.DataFrame(rows)


def strength_matrix_rows(diagnostics: pd.DataFrame) -> pd.DataFrame:
    """Summarize whether the current intervention-fairness claim survives module-diagnostics audit stress tests."""
    rows: list[dict[str, Any]] = []
    if diagnostics.empty:
        return pd.DataFrame(
            [
                {
                    "candidate_claim": "intervention_fairness_cross_module",
                    "rating": "Reject",
                    "evidence": "diagnostics_empty",
                    "next_action": "Generate module heterogeneity diagnostics before using this claim.",
                }
            ]
        )

    focus = diagnostics.copy()
    n = len(focus)
    auc_ge = int((focus["auc"] >= 0.75).sum())
    support_ge = int((focus["support_recall_gap_k10"] >= 0.10).sum())
    cal_ok = int((focus["abs_calibration_gap"] <= 0.05).sum())
    modules = int(focus["heldout_module"].nunique())
    failing_modules = sorted(focus.loc[(focus["auc"] < 0.75) | (focus["support_recall_gap_k10"] < 0.10), "heldout_module"].unique())

    if auc_ge == n and support_ge == n and cal_ok >= math.ceil(0.8 * n):
        rating = "Strong"
    elif auc_ge >= math.ceil(0.75 * n) and support_ge >= math.ceil(0.5 * n):
        rating = "Medium"
    elif auc_ge >= math.ceil(0.5 * n) or support_ge >= math.ceil(0.25 * n):
        rating = "Weak"
    else:
        rating = "Reject"

    rows.append(
        {
            "candidate_claim": "intervention_fairness_cross_module",
            "rating": rating,
            "evidence": (
                f"rows={n}; modules={modules}; auc_ge_075={auc_ge}/{n}; "
                f"support_gap_ge_10pp={support_ge}/{n}; abs_calibration_gap_le_05={cal_ok}/{n}; "
                f"failing_modules={failing_modules}"
            ),
            "next_action": (
                "Use as main claim only if this reaches Strong; otherwise diagnose failing modules and treat as a boundary."
            ),
        }
    )

    failure_rows = focus[(focus["auc"] < 0.75) | (focus["support_recall_gap_k10"] < 0.10)]
    boundary_rating = "Strong" if not failure_rows.empty else "Medium"
    rows.append(
        {
            "candidate_claim": "deployment_boundary_module_heterogeneity",
            "rating": boundary_rating,
            "evidence": (
                f"boundary_rows={len(failure_rows)}; failing_modules={sorted(failure_rows['heldout_module'].unique())}; "
                f"min_auc={focus['auc'].min():.3f}; min_support_gap={focus['support_recall_gap_k10'].min():.3f}"
            ),
            "next_action": "Test whether distribution shift, assessment timing, or calibration explains the module boundary.",
        }
    )

    high_cal = int((focus["abs_calibration_gap"] > 0.05).sum())
    rows.append(
        {
            "candidate_claim": "calibration_or_distribution_shift_mechanism",
            "rating": "Medium" if high_cal else "Weak",
            "evidence": f"abs_calibration_gap_gt_05={high_cal}/{n}; max_abs_calibration_gap={focus['abs_calibration_gap'].max():.3f}",
            "next_action": "If calibration drift aligns with weak modules, run subgroup calibration or post-processing tests.",
        }
    )
    return pd.DataFrame(rows)


def markdown_table(df: pd.DataFrame) -> str:
    if df.empty:
        return "_No rows._"
    columns = list(df.columns)
    lines = [
        "| " + " | ".join(columns) + " |",
        "| " + " | ".join(["---"] * len(columns)) + " |",
    ]
    for _, row in df.iterrows():
        values = [str(row[col]).replace("|", "/") for col in columns]
        lines.append("| " + " | ".join(values) + " |")
    return "\n".join(lines)


def main() -> None:
    args = parse_args()
    ensure_project_dirs(ROOT)
    tag = args.tag or datetime.now().strftime("%Y%m%d_%H%M%S")
    exp_id = f"exp_10_module_heterogeneity_{tag}"
    data_dir = ROOT / args.data_dir
    label_col = label_column(args.label)

    tables = load_oulad_tables(data_dir)
    profile_frames = [
        module_profile_rows(
            add_outcome_labels(tables["studentInfo"]),
            tables["studentVle"],
            tables["assessments"],
            window=window,
        )
        for window in args.windows
    ]
    profiles = pd.concat(profile_frames, ignore_index=True)

    diagnostic_frames = []
    for window in args.windows:
        df = build_for_window(data_dir, window)
        if args.max_rows and args.max_rows < len(df):
            df = df.sample(args.max_rows, random_state=args.seed).reset_index(drop=True)
        diagnostics = diagnostic_rows_for_window(
            df,
            window=window,
            label_col=label_col,
            label=args.label,
            model_name=args.model,
            feature_set_names=args.feature_sets,
            group_column=args.group_column,
            k=args.k,
            min_group_size=args.min_group_size,
            seed=args.seed,
        )
        diagnostic_frames.append(diagnostics)
    diagnostics = pd.concat(diagnostic_frames, ignore_index=True) if diagnostic_frames else pd.DataFrame()
    merged = diagnostics.merge(profiles, on=["heldout_module", "window"], how="left")
    strength = strength_matrix_rows(merged)

    diagnostics_path = ROOT / "results" / "tables" / f"{exp_id}_diagnostics.csv"
    profiles_path = ROOT / "results" / "tables" / f"{exp_id}_module_profiles.csv"
    strength_csv_path = ROOT / "results" / "tables" / f"{exp_id}_strength_matrix.csv"
    strength_md_path = ROOT / "docs" / "evidence" / "experimental_strength_matrix.md"
    report_path = ROOT / "docs" / "experiments" / "exp_10_module_heterogeneity.md"

    write_csv(merged, diagnostics_path)
    write_csv(profiles, profiles_path)
    write_csv(strength, strength_csv_path)

    report_path.write_text(
        "\n".join(
            [
                "# EXP-10 Module Heterogeneity Diagnostics",
                "",
                "## Purpose",
                "Diagnose why leave-one-module-out intervention-fairness evidence is uneven across OULAD modules.",
                "",
                "## Configuration",
                f"- Label: `{args.label}`",
                f"- Model: `{args.model}`",
                f"- Feature sets: `{', '.join(args.feature_sets)}`",
                f"- Windows: `{args.windows}`",
                f"- Group column: `{args.group_column}`",
                f"- Top-k capacity: `{args.k}`",
                f"- Minimum group size: `{args.min_group_size}`",
                "",
                "## Outputs",
                f"- `{diagnostics_path.relative_to(ROOT)}`",
                f"- `{profiles_path.relative_to(ROOT)}`",
                f"- `{strength_csv_path.relative_to(ROOT)}`",
                f"- `{strength_md_path.relative_to(ROOT)}`",
                "",
                "## Current Strength Matrix",
                markdown_table(strength),
                "",
                "## Interpretation Rule",
                "Do not use a cross-module claim unless the strength matrix rates it Strong. Medium or Weak ratings should be treated as boundary evidence and should trigger follow-up diagnostics.",
                "",
            ]
        ),
        encoding="utf-8",
    )

    strength_md_path.write_text(
        "\n".join(
            [
                "# Experimental Strength Matrix",
                "",
                "## Purpose",
                "Track whether candidate contributions are Strong, Medium, Weak, or Reject under the experiment-first goal.",
                "",
                "## Latest module-diagnostics audit Rating",
                markdown_table(strength),
                "",
                "## Evidence Standard",
                "Strong claims require predictive usability, stable intervention consequences, uncertainty or robustness support, mechanism evidence, and recorded negative evidence. Medium/Weak claims cannot carry the main paper alone.",
                "",
            ]
        ),
        encoding="utf-8",
    )

    append_registry(
        ROOT / "docs" / "experiments" / "experiment_registry.md",
        exp_id,
        "module-diagnostics audit",
        "complete",
        str(strength.iloc[0]["rating"]).lower() if not strength.empty else "reject",
        [
            str(diagnostics_path.relative_to(ROOT)),
            str(profiles_path.relative_to(ROOT)),
            str(strength_csv_path.relative_to(ROOT)),
            str(report_path.relative_to(ROOT)),
            str(strength_md_path.relative_to(ROOT)),
        ],
        "Module heterogeneity diagnostics generated to stress-test cross-module intervention-fairness claims before any further formal reporting.",
    )
    print(f"Wrote {diagnostics_path.relative_to(ROOT)}")
    print(f"Wrote {profiles_path.relative_to(ROOT)}")
    print(f"Wrote {strength_csv_path.relative_to(ROOT)}")
    print(f"Wrote {report_path.relative_to(ROOT)}")
    print(f"Wrote {strength_md_path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
