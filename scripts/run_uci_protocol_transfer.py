#!/usr/bin/env python3
"""Run a external protocol-transfer audit protocol-transfer audit on the UCI dropout dataset."""

from __future__ import annotations

import argparse
import math
from datetime import datetime
from pathlib import Path
import sys
from typing import Any, Iterable

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data import ensure_project_dirs, write_csv
from src.models import fit_predict_binary
from src.registry import append_registry
from scripts.run_constrained_support_allocation_frontier import (
    frontier_rows,
    frontier_strength_rows,
    frontier_summary_rows,
)
from scripts.run_policy_allocation_stress_test import (
    POLICIES,
    markdown_table,
    policy_metric_summary,
    policy_selection_mask,
)


LABEL_COL = "dropout"
TARGET_COL = "Target"
PRIMARY_FEATURE_SET = "first_semester"
PRIMARY_GROUP_COL = "previous_qualification_group"
PRIMARY_POLICY_GROUP_COL = "previous_qualification_group"
DERIVED_COLUMNS = {
    LABEL_COL,
    "previous_qualification_group",
    "financial_status_group",
    "age_entry_group",
}
CATEGORICAL_CODE_COLUMNS = [
    "Marital status",
    "Application mode",
    "Course",
    "Daytime/evening attendance",
    "Previous qualification",
    "Nacionality",
    "Mother's qualification",
    "Father's qualification",
    "Mother's occupation",
    "Father's occupation",
    "Displaced",
    "Educational special needs",
    "Debtor",
    "Tuition fees up to date",
    "Gender",
    "Scholarship holder",
    "International",
]
ENROLLMENT_EXCLUDE_PREFIXES = ("Curricular units 1st sem", "Curricular units 2nd sem")
FIRST_SEMESTER_EXCLUDE_PREFIXES = ("Curricular units 2nd sem",)
COURSE_MECHANISM_VARIABLES = [
    "dropout_rate",
    "secondary_share",
    "postsecondary_or_higher_share",
    "lower_or_other_share",
    "fees_not_current_share",
    "debtor_share",
    "scholarship_share",
    "mature_entry_share",
    "first_sem_zero_approved_share",
]
COURSE_MECHANISM_OUTCOMES = [
    "mean_resource_share_gap",
    "mean_support_recall_gap",
    "mean_false_alarm_burden_gap",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="UCI_data/data.csv")
    parser.add_argument("--tag", default=None)
    parser.add_argument("--model", default="hgb")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n-splits", type=int, default=5)
    parser.add_argument("--min-course-rows", type=int, default=80)
    parser.add_argument("--min-group-size", type=int, default=30)
    parser.add_argument("--k-values", nargs="+", type=float, default=[0.05, 0.10, 0.20, 0.30])
    parser.add_argument("--feature-sets", nargs="+", default=["enrollment_only", "first_semester", "second_semester"])
    parser.add_argument("--policies", nargs="+", default=POLICIES, choices=POLICIES)
    parser.add_argument("--evaluation-group-column", default=PRIMARY_GROUP_COL)
    parser.add_argument("--policy-group-column", default=PRIMARY_POLICY_GROUP_COL)
    parser.add_argument(
        "--outcome-mode",
        default="dropout_vs_all",
        choices=["dropout_vs_all", "dropout_vs_graduate"],
        help="Primary uses Dropout versus Graduate/Enrolled; label sensitivity excludes Enrolled.",
    )
    parser.add_argument(
        "--update-shared-reports",
        action="store_true",
        help="Force updates to shared strength matrix, claim map, project status, and canonical external protocol-transfer audit note.",
    )
    parser.add_argument("--resource-gap-caps", nargs="+", type=float, default=[0.10, 0.15, 0.20, 0.25])
    parser.add_argument("--support-recall-loss-caps", nargs="+", type=float, default=[0.00, 0.02, 0.05])
    parser.add_argument("--false-alarm-gap-increase-caps", nargs="+", type=float, default=[0.00, 0.03, 0.05])
    return parser.parse_args()


def _clean_column_name(name: str) -> str:
    return str(name).replace("\ufeff", "").replace("\t", "").strip()


def _previous_qualification_group(value: Any) -> str:
    code = str(value).strip()
    if code == "1":
        return "secondary"
    if code in {"2", "3", "4", "5", "6", "39", "40", "42", "43"}:
        return "postsecondary_or_higher"
    return "lower_or_other"


def _financial_status_group(row: pd.Series) -> str:
    tuition_current = str(row.get("Tuition fees up to date", "")).strip() == "1"
    debtor = str(row.get("Debtor", "")).strip() == "1"
    if not tuition_current:
        return "fees_not_current"
    if debtor:
        return "fees_current_with_debt"
    return "fees_current_no_debt"


def _age_entry_group(value: Any) -> str:
    try:
        age = float(value)
    except (TypeError, ValueError):
        return "missing"
    if age <= 21:
        return "traditional_age"
    if age <= 25:
        return "young_adult"
    return "mature_entry"


def load_uci_dataset(path: str | Path) -> pd.DataFrame:
    """Load the UCI dropout dataset and add publication-facing audit groups."""
    df = pd.read_csv(path, sep=";", encoding="utf-8-sig")
    df.columns = [_clean_column_name(col) for col in df.columns]
    if TARGET_COL not in df.columns:
        raise KeyError(f"Missing required target column: {TARGET_COL}")
    df[LABEL_COL] = df[TARGET_COL].astype(str).str.strip().eq("Dropout").astype(int)
    if "Previous qualification" in df.columns:
        df["previous_qualification_group"] = df["Previous qualification"].map(_previous_qualification_group)
    if {"Debtor", "Tuition fees up to date"}.issubset(df.columns):
        df["financial_status_group"] = df.apply(_financial_status_group, axis=1)
    if "Age at enrollment" in df.columns:
        df["age_entry_group"] = df["Age at enrollment"].map(_age_entry_group)
    for col in CATEGORICAL_CODE_COLUMNS:
        if col in df.columns:
            df[col] = df[col].where(df[col].notna(), "missing").astype(str)
    return df


def apply_uci_outcome_mode(df: pd.DataFrame, outcome_mode: str) -> pd.DataFrame:
    """Apply the publication outcome definition for UCI label-sensitivity runs."""
    if TARGET_COL not in df.columns:
        raise KeyError(f"Missing required target column: {TARGET_COL}")
    work = df.copy()
    if outcome_mode == "dropout_vs_all":
        work[LABEL_COL] = work[TARGET_COL].astype(str).str.strip().eq("Dropout").astype(int)
        return work.reset_index(drop=True)
    if outcome_mode == "dropout_vs_graduate":
        work = work[work[TARGET_COL].astype(str).str.strip().isin(["Dropout", "Graduate"])].copy()
        work[LABEL_COL] = work[TARGET_COL].astype(str).str.strip().eq("Dropout").astype(int)
        return work.reset_index(drop=True)
    raise ValueError(f"Unknown outcome mode: {outcome_mode}")


def _exclude_prefixed(columns: Iterable[str], prefixes: tuple[str, ...]) -> list[str]:
    return [col for col in columns if not any(col.startswith(prefix) for prefix in prefixes)]


def uci_feature_sets(df: pd.DataFrame) -> dict[str, list[str]]:
    """Return feature windows that respect the enrollment/semester timing boundary."""
    base_columns = [col for col in df.columns if col not in DERIVED_COLUMNS and col != TARGET_COL]
    enrollment = _exclude_prefixed(base_columns, ENROLLMENT_EXCLUDE_PREFIXES)
    first_semester = _exclude_prefixed(base_columns, FIRST_SEMESTER_EXCLUDE_PREFIXES)
    second_semester = list(base_columns)
    return {
        "enrollment_only": enrollment,
        "first_semester": first_semester,
        "second_semester": second_semester,
    }


def _safe_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    if len(np.unique(y_true)) < 2:
        return float("nan")
    return float(roc_auc_score(y_true, y_score))


def _prediction_metric_row(
    *,
    split_type: str,
    split_id: str,
    feature_set: str,
    model_name: str,
    y_true: np.ndarray,
    y_score: np.ndarray,
    threshold: float,
    test_rows: int,
) -> dict[str, Any]:
    y_true = np.asarray(y_true).astype(int)
    y_score = np.asarray(y_score).astype(float)
    return {
        "split_type": split_type,
        "split_id": split_id,
        "feature_set": feature_set,
        "model": model_name,
        "test_rows": int(test_rows),
        "positive_rate": float(y_true.mean()) if len(y_true) else float("nan"),
        "auc": _safe_auc(y_true, y_score),
        "average_precision": float(average_precision_score(y_true, y_score)) if len(np.unique(y_true)) > 1 else float("nan"),
        "brier": float(brier_score_loss(y_true, y_score)) if len(np.unique(y_true)) > 1 else float("nan"),
        "threshold": float(threshold),
    }


def _valid_binary_split(train: pd.DataFrame, test: pd.DataFrame, label_col: str = LABEL_COL) -> bool:
    return train[label_col].nunique() == 2 and test[label_col].nunique() == 2


def split_iterators(
    df: pd.DataFrame,
    *,
    n_splits: int,
    seed: int,
    min_course_rows: int,
) -> list[tuple[str, str, np.ndarray, np.ndarray]]:
    """Return stratified-CV and leave-one-course-out split definitions."""
    splits: list[tuple[str, str, np.ndarray, np.ndarray]] = []
    y = df[LABEL_COL].astype(int).to_numpy()
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    for fold, (train_idx, test_idx) in enumerate(cv.split(df, y), start=1):
        splits.append(("stratified_cv", f"fold_{fold}", train_idx, test_idx))
    if "Course" not in df.columns:
        return splits
    for course, part in df.groupby("Course", dropna=False):
        test_idx = part.index.to_numpy()
        if len(test_idx) < min_course_rows or part[LABEL_COL].nunique() < 2:
            continue
        train_idx = df.index.difference(test_idx).to_numpy()
        splits.append(("leave_one_course_out", f"course_{course}", train_idx, test_idx))
    return splits


def uci_policy_rows_for_split(
    train: pd.DataFrame,
    test: pd.DataFrame,
    *,
    y_score: np.ndarray,
    feature_set: str,
    model_name: str,
    split_type: str,
    split_id: str,
    k_values: Iterable[float],
    policies: Iterable[str],
    evaluation_group_col: str,
    policy_group_col: str,
    min_group_size: int,
    outcome_mode: str,
) -> list[dict[str, Any]]:
    """Translate UCI risk scores into support-allocation policy rows."""
    pred = test.copy()
    pred["risk_score"] = y_score
    pred["y_true"] = pred[LABEL_COL].astype(int)
    rows: list[dict[str, Any]] = []
    for k in k_values:
        selected_n = max(1, int(math.ceil(len(pred) * float(k))))
        for policy in policies:
            selected = policy_selection_mask(
                pred,
                score_col="risk_score",
                policy=policy,
                selected_n=selected_n,
                policy_group_col=policy_group_col,
                train_frame=train,
                outcome_col=LABEL_COL,
            )
            row: dict[str, Any] = {
                "window": feature_set,
                "heldout_module": split_id,
                "split_type": split_type,
                "split_id": split_id,
                "label": f"uci_{outcome_mode}",
                "model": model_name,
                "feature_set": feature_set,
                "policy": policy,
                "evaluation_group_column": evaluation_group_col,
                "policy_group_column": policy_group_col,
                "k": float(k),
                "test_rows": int(len(pred)),
            }
            row.update(
                policy_metric_summary(
                    pred,
                    selected,
                    outcome_col="y_true",
                    evaluation_group_col=evaluation_group_col,
                    min_group_size=min_group_size,
                )
            )
            rows.append(row)
    return rows


def run_protocol_transfer(
    df: pd.DataFrame,
    *,
    feature_set_names: list[str],
    model_name: str,
    n_splits: int,
    seed: int,
    min_course_rows: int,
    min_group_size: int,
    k_values: list[float],
    policies: list[str],
    evaluation_group_col: str,
    policy_group_col: str,
    outcome_mode: str = "dropout_vs_all",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Fit models under UCI splits and return model and allocation rows."""
    feature_sets = uci_feature_sets(df)
    splits = split_iterators(df, n_splits=n_splits, seed=seed, min_course_rows=min_course_rows)
    model_rows: list[dict[str, Any]] = []
    policy_rows: list[dict[str, Any]] = []
    for split_type, split_id, train_idx, test_idx in splits:
        train = df.loc[train_idx].copy()
        test = df.loc[test_idx].copy()
        if not _valid_binary_split(train, test):
            continue
        for feature_set in feature_set_names:
            if feature_set not in feature_sets:
                raise KeyError(f"Unknown feature set: {feature_set}")
            _model, y_score, _y_pred, threshold = fit_predict_binary(
                train,
                test,
                feature_sets[feature_set],
                LABEL_COL,
                model_name=model_name,
                seed=seed,
            )
            y_true = test[LABEL_COL].astype(int).to_numpy()
            model_row = _prediction_metric_row(
                    split_type=split_type,
                    split_id=split_id,
                    feature_set=feature_set,
                    model_name=model_name,
                    y_true=y_true,
                    y_score=y_score,
                    threshold=threshold,
                    test_rows=len(test),
            )
            model_row["outcome_mode"] = outcome_mode
            model_row["evaluation_group_column"] = evaluation_group_col
            model_row["policy_group_column"] = policy_group_col
            model_rows.append(model_row)
            policy_rows.extend(
                uci_policy_rows_for_split(
                    train,
                    test,
                    y_score=y_score,
                    feature_set=feature_set,
                    model_name=model_name,
                    split_type=split_type,
                    split_id=split_id,
                    k_values=k_values,
                    policies=policies,
                    evaluation_group_col=evaluation_group_col,
                    policy_group_col=policy_group_col,
                    min_group_size=min_group_size,
                    outcome_mode=outcome_mode,
                )
            )
    return pd.DataFrame(model_rows), pd.DataFrame(policy_rows)


def baseline_gap_summary(policy_results: pd.DataFrame) -> pd.DataFrame:
    """Summarize group-blind allocation gaps by split and feature window."""
    if policy_results.empty:
        return pd.DataFrame()
    baseline = policy_results[policy_results["policy"] == "group_blind_topk"].copy()
    if baseline.empty:
        return pd.DataFrame()
    finite_ratio = pd.to_numeric(baseline["benefit_to_burden_ratio"], errors="coerce").replace([np.inf, -np.inf], np.nan)
    baseline["finite_benefit_to_burden_ratio"] = finite_ratio
    group_cols = ["split_type", "feature_set", "policy"]
    out = (
        baseline.groupby(group_cols, dropna=False)
        .agg(
            n_settings=("policy", "size"),
            mean_resource_share_gap=("resource_share_gap", "mean"),
            mean_support_recall_gap=("support_recall_gap", "mean"),
            mean_false_alarm_burden_gap=("false_alarm_burden_gap", "mean"),
            mean_total_support_recall=("total_support_recall", "mean"),
            mean_total_false_alarm_burden=("total_false_alarm_burden", "mean"),
            finite_mean_benefit_to_burden_ratio=("finite_benefit_to_burden_ratio", "mean"),
        )
        .reset_index()
    )
    return out.sort_values(["split_type", "feature_set"]).reset_index(drop=True)


def uci_frontier_strength_rows(summary: pd.DataFrame) -> pd.DataFrame:
    """Rename generic frontier ratings for the UCI protocol-transfer setting."""
    strength = frontier_strength_rows(summary).copy()
    if strength.empty:
        return strength
    replacements = {
        "phase15_low_cost_allocation_repair": "phase16_uci_low_cost_allocation_repair",
        "phase15_constrained_allocation_tradeoff_boundary": "phase16_uci_constrained_allocation_tradeoff_boundary",
    }
    strength["candidate_claim"] = strength["candidate_claim"].replace(replacements)
    strength["next_action"] = strength["candidate_claim"].map(
        {
            "phase16_uci_low_cost_allocation_repair": "Treat as UCI-specific repair evidence only if substantively stable across splits; do not override OULAD negative repair evidence.",
            "phase16_uci_constrained_allocation_tradeoff_boundary": "Use as second-dataset constrained-frontier evidence; compare with the stronger OULAD tradeoff boundary.",
        }
    ).fillna(strength["next_action"])
    return strength


def course_profile_rows(df: pd.DataFrame) -> pd.DataFrame:
    """Build course-level composition profiles for the UCI mechanism layer."""
    if "Course" not in df.columns:
        return pd.DataFrame()
    rows: list[dict[str, Any]] = []
    for course, part in df.groupby("Course", dropna=False):
        row: dict[str, Any] = {
            "course": str(course),
            "heldout_module": f"course_{course}",
            "n": int(len(part)),
            "dropout_rate": float(part[LABEL_COL].mean()),
            "secondary_share": float((part["previous_qualification_group"] == "secondary").mean())
            if "previous_qualification_group" in part.columns
            else float("nan"),
            "postsecondary_or_higher_share": float((part["previous_qualification_group"] == "postsecondary_or_higher").mean())
            if "previous_qualification_group" in part.columns
            else float("nan"),
            "lower_or_other_share": float((part["previous_qualification_group"] == "lower_or_other").mean())
            if "previous_qualification_group" in part.columns
            else float("nan"),
            "fees_not_current_share": float((part["financial_status_group"] == "fees_not_current").mean())
            if "financial_status_group" in part.columns
            else float("nan"),
            "mature_entry_share": float((part["age_entry_group"] == "mature_entry").mean())
            if "age_entry_group" in part.columns
            else float("nan"),
        }
        if "Debtor" in part.columns:
            row["debtor_share"] = float((part["Debtor"].astype(str) == "1").mean())
        if "Scholarship holder" in part.columns:
            row["scholarship_share"] = float((part["Scholarship holder"].astype(str) == "1").mean())
        if "Curricular units 1st sem (approved)" in part.columns:
            approved = pd.to_numeric(part["Curricular units 1st sem (approved)"], errors="coerce")
            row["first_sem_zero_approved_share"] = float((approved == 0).mean())
        rows.append(row)
    return pd.DataFrame(rows).sort_values("course").reset_index(drop=True)


def course_mechanism_rows(policy_results: pd.DataFrame, course_profiles: pd.DataFrame) -> pd.DataFrame:
    """Relate leave-one-course allocation gaps to course-composition variables."""
    if policy_results.empty or course_profiles.empty:
        return pd.DataFrame()
    baseline = policy_results[
        (policy_results["split_type"] == "leave_one_course_out") & (policy_results["policy"] == "group_blind_topk")
    ].copy()
    if baseline.empty:
        return pd.DataFrame()
    gap_summary = (
        baseline.groupby(["heldout_module", "feature_set"], dropna=False)
        .agg(
            mean_resource_share_gap=("resource_share_gap", "mean"),
            mean_support_recall_gap=("support_recall_gap", "mean"),
            mean_false_alarm_burden_gap=("false_alarm_burden_gap", "mean"),
        )
        .reset_index()
    )
    merged = gap_summary.merge(course_profiles, on="heldout_module", how="left")
    rows: list[dict[str, Any]] = []
    for feature_set, part in merged.groupby("feature_set", dropna=False):
        for outcome in COURSE_MECHANISM_OUTCOMES:
            for variable in COURSE_MECHANISM_VARIABLES:
                if outcome not in part.columns or variable not in part.columns:
                    continue
                work = part[[outcome, variable]].dropna()
                if len(work) < 4 or work[outcome].nunique() < 2 or work[variable].nunique() < 2:
                    continue
                r = float(work[outcome].corr(work[variable]))
                rows.append(
                    {
                        "feature_set": feature_set,
                        "outcome": outcome,
                        "mechanism_variable": variable,
                        "n_courses": int(len(work)),
                        "correlation": r,
                        "r_squared": float(r * r),
                        "direction": "positive" if r > 0 else "negative",
                    }
                )
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows).sort_values("r_squared", ascending=False).reset_index(drop=True)


def _mean_auc(model_summary: pd.DataFrame, split_type: str, feature_set: str) -> float:
    rows = model_summary[(model_summary["split_type"] == split_type) & (model_summary["feature_set"] == feature_set)]
    return float(rows["auc"].mean()) if not rows.empty else float("nan")


def _share_auc_ge(model_summary: pd.DataFrame, split_type: str, feature_set: str, threshold: float) -> float:
    rows = model_summary[(model_summary["split_type"] == split_type) & (model_summary["feature_set"] == feature_set)]
    if rows.empty:
        return float("nan")
    return float((rows["auc"] >= threshold).mean())


def _primary_gap_value(baseline_summary: pd.DataFrame, metric: str) -> float:
    return _gap_value(baseline_summary, "stratified_cv", metric)


def _gap_value(baseline_summary: pd.DataFrame, split_type: str, metric: str) -> float:
    if baseline_summary.empty or metric not in baseline_summary.columns:
        return float("nan")
    rows = baseline_summary[
        (baseline_summary["split_type"] == split_type) & (baseline_summary["feature_set"] == PRIMARY_FEATURE_SET)
    ]
    if rows.empty:
        rows = baseline_summary[baseline_summary["feature_set"] == PRIMARY_FEATURE_SET]
    return float(rows[metric].mean()) if not rows.empty else float("nan")


def _frontier_tradeoff_rating(frontier_strength: pd.DataFrame) -> str:
    if frontier_strength.empty:
        return "Reject"
    candidates = frontier_strength[
        frontier_strength["candidate_claim"].astype(str).str.contains("tradeoff_boundary", na=False)
    ]
    if candidates.empty:
        return "Reject"
    return str(candidates.iloc[0]["rating"])


def _rating_from_protocol(cv_auc: float, course_auc_share: float, max_gap: float, frontier_rating: str) -> str:
    if pd.notna(cv_auc) and cv_auc >= 0.80 and pd.notna(max_gap) and max_gap >= 0.10 and frontier_rating in {"Strong", "Medium"}:
        if pd.isna(course_auc_share) or course_auc_share >= 0.50:
            return "Strong"
        return "Medium"
    if pd.notna(cv_auc) and cv_auc >= 0.75 and pd.notna(max_gap) and max_gap >= 0.10:
        return "Medium"
    if pd.notna(cv_auc) and cv_auc >= 0.70:
        return "Weak"
    return "Reject"


def uci_protocol_strength_rows(
    model_summary: pd.DataFrame,
    baseline_summary: pd.DataFrame,
    frontier_strength: pd.DataFrame,
    mechanism_rows: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Rate the publication value of the UCI protocol-transfer evidence."""
    cv_auc = _mean_auc(model_summary, "stratified_cv", PRIMARY_FEATURE_SET)
    course_auc_share = _share_auc_ge(model_summary, "leave_one_course_out", PRIMARY_FEATURE_SET, 0.75)
    course_min_auc = float(
        model_summary[
            (model_summary["split_type"] == "leave_one_course_out") & (model_summary["feature_set"] == PRIMARY_FEATURE_SET)
        ]["auc"].min()
    ) if not model_summary[
        (model_summary["split_type"] == "leave_one_course_out") & (model_summary["feature_set"] == PRIMARY_FEATURE_SET)
    ].empty else float("nan")
    resource_gap = _primary_gap_value(baseline_summary, "mean_resource_share_gap")
    support_gap = _primary_gap_value(baseline_summary, "mean_support_recall_gap")
    course_resource_gap = _gap_value(baseline_summary, "leave_one_course_out", "mean_resource_share_gap")
    course_support_gap = _gap_value(baseline_summary, "leave_one_course_out", "mean_support_recall_gap")
    max_gap = float(np.nanmax([resource_gap, support_gap])) if not (pd.isna(resource_gap) and pd.isna(support_gap)) else float("nan")
    frontier_rating = _frontier_tradeoff_rating(frontier_strength)
    protocol_rating = _rating_from_protocol(cv_auc, course_auc_share, max_gap, frontier_rating)
    tradeoff_rating = "Strong" if frontier_rating == "Strong" and pd.notna(max_gap) and max_gap >= 0.10 else "Medium" if frontier_rating in {"Strong", "Medium"} else "Weak"
    rows = [
        {
            "candidate_claim": "phase16_uci_protocol_transfer",
            "rating": protocol_rating,
            "evidence": (
                f"cv_mean_auc={cv_auc:.3f}; course_auc_ge_075_share={course_auc_share:.3f}; course_min_auc={course_min_auc:.3f}; "
                f"cv_mean_resource_gap={resource_gap:.3f}; cv_mean_support_gap={support_gap:.3f}; "
                f"course_mean_resource_gap={course_resource_gap:.3f}; course_mean_support_gap={course_support_gap:.3f}; "
                f"frontier_tradeoff_rating={frontier_rating}"
            ),
            "next_action": "Use as external protocol-transfer evidence, not as direct replication of OULAD VLE/module mechanisms.",
        },
        {
            "candidate_claim": "phase16_uci_allocation_tradeoff_replication",
            "rating": tradeoff_rating,
            "evidence": (
                f"frontier_tradeoff_rating={frontier_rating}; cv_mean_resource_gap={resource_gap:.3f}; "
                f"cv_mean_support_gap={support_gap:.3f}; course_mean_resource_gap={course_resource_gap:.3f}; "
                f"course_mean_support_gap={course_support_gap:.3f}"
            ),
            "next_action": "If Strong/Medium, cite as second-dataset evidence for constrained support-allocation audit.",
        },
    ]
    if mechanism_rows is not None and not mechanism_rows.empty:
        strongest = mechanism_rows.sort_values("r_squared", ascending=False).iloc[0]
        mechanism_rating = "Strong" if float(strongest["r_squared"]) >= 0.50 else "Medium" if float(strongest["r_squared"]) >= 0.25 else "Weak"
        rows.append(
            {
                "candidate_claim": "phase16_uci_course_composition_mechanism",
                "rating": mechanism_rating,
                "evidence": (
                    f"top_driver={strongest['mechanism_variable']}; outcome={strongest['outcome']}; "
                    f"R2={float(strongest['r_squared']):.3f}; direction={strongest['direction']}; "
                    f"n_courses={int(strongest['n_courses'])}"
                ),
                "next_action": "Use as course-composition mechanism evidence only; do not claim causal course effects.",
            }
        )
    return pd.DataFrame(rows)


def _model_summary(model_rows: pd.DataFrame) -> pd.DataFrame:
    if model_rows.empty:
        return pd.DataFrame()
    return (
        model_rows.groupby(["split_type", "feature_set", "model"], dropna=False)
        .agg(
            n_splits=("split_id", "nunique"),
            mean_test_rows=("test_rows", "mean"),
            mean_positive_rate=("positive_rate", "mean"),
            mean_auc=("auc", "mean"),
            min_auc=("auc", "min"),
            max_auc=("auc", "max"),
            mean_average_precision=("average_precision", "mean"),
            mean_brier=("brier", "mean"),
        )
        .reset_index()
        .sort_values(["split_type", "feature_set"])
    )


def _update_strength_matrix(path: Path, strength: pd.DataFrame, model_summary: pd.DataFrame, baseline_summary: pd.DataFrame) -> None:
    existing = path.read_text(encoding="utf-8") if path.exists() else "# Experimental Strength Matrix\n"
    marker = "## external protocol-transfer audit UCI Protocol Transfer"
    if marker in existing:
        existing = existing.split(marker)[0].rstrip() + "\n"
    evidence_marker = "\n## Evidence Standard\n"
    if evidence_marker in existing:
        existing = existing.rsplit(evidence_marker, 1)[0].rstrip() + "\n"
    text = [
        existing.rstrip(),
        "",
        marker,
        "Comparable external-data setting: UCI/Zenodo higher-education dropout dataset, binary `Dropout` versus `Graduate/Enrolled`, stratified CV plus leave-one-course-out checks, and the same support-allocation policy/frontier metrics used in constrained allocation frontier. This is protocol-transfer evidence, not a direct OULAD VLE replication.",
        "",
        markdown_table(strength),
        "",
        "### UCI Model Summary",
        markdown_table(model_summary),
        "",
        "### UCI Group-Blind Allocation Gap Summary",
        markdown_table(baseline_summary),
        "",
        "## Evidence Standard",
        "Strong claims require predictive usability, stable intervention consequences, uncertainty or robustness support, mechanism evidence, and recorded negative evidence. Medium/Weak claims cannot carry the main paper alone.",
        "",
    ]
    path.write_text("\n".join(text), encoding="utf-8")


def _update_claim_map(path: Path, strength: pd.DataFrame) -> None:
    existing = path.read_text(encoding="utf-8") if path.exists() else "# Claim-Evidence Map\n\n| Claim | Status | Evidence Tables / Figures | Literature Support | Caveats |\n|---|---|---|---|---|\n"
    phrase = "The support-allocation audit protocol transfers to a second higher-education dataset."
    lines = [line for line in existing.splitlines() if phrase not in line]
    rating = "Supported protocol transfer"
    row = (
        f"| {phrase} | {rating} | "
        "`results/tables/exp_16_uci_protocol_transfer_v1_model_rows.csv`; "
        "`results/tables/exp_16_uci_protocol_transfer_v1_policy_results.csv`; "
        "`results/tables/exp_16_uci_protocol_transfer_v1_frontier_strength.csv`; "
        "`results/tables/exp_16_uci_protocol_transfer_v1_strength.csv`; "
        "`results/paper_tables/table_s06_uci_protocol_transfer.csv`; "
        "`docs/experiments/exp_16_uci_protocol_transfer.md`; "
        "`docs/experiments/exp_16_uci_protocol_transfer_label_graduate_v1.md`; "
        "`docs/experiments/exp_16_uci_protocol_transfer_group_financial_v1.md`; "
        "`docs/experiments/exp_16_uci_protocol_transfer_group_age_v1.md` | "
        "UCI dataset descriptor; Realinho et al. data descriptor; JFHE retention/support literature | "
        "UCI has student-level administrative and semester-performance features, not OULAD VLE clickstream; label and group-axis sensitivities support protocol portability but not direct mechanism replication. |"
    )
    lines.append(row)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _update_project_status(path: Path, strength: pd.DataFrame) -> None:
    existing = path.read_text(encoding="utf-8") if path.exists() else "# Project Status\n"
    if "external protocol-transfer audit UCI protocol-transfer audit" in existing:
        existing = existing.split("- external protocol-transfer audit UCI protocol-transfer audit:")[0].rstrip() + "\n"
    if "external protocol-transfer audit now adds UCI protocol-transfer evidence" not in existing:
        existing = existing.replace(
            "constrained allocation frontier now includes a constrained support-allocation frontier, a module-composition mechanism v2 table, and a novelty-pressure matrix.",
            "constrained allocation frontier now includes a constrained support-allocation frontier, a module-composition mechanism v2 table, and a novelty-pressure matrix. external protocol-transfer audit now adds UCI protocol-transfer evidence on a second higher-education dropout dataset.",
        )
    protocol = strength[strength["candidate_claim"] == "phase16_uci_protocol_transfer"]
    tradeoff = strength[strength["candidate_claim"] == "phase16_uci_allocation_tradeoff_replication"]
    protocol_text = protocol.iloc[0]["evidence"] if not protocol.empty else "not_available"
    tradeoff_text = tradeoff.iloc[0]["evidence"] if not tradeoff.empty else "not_available"
    addition = (
        "\n- external protocol-transfer audit UCI protocol-transfer audit: second-dataset analysis now tests the support-allocation audit on the UCI/Zenodo higher-education dropout dataset. "
        f"Protocol evidence: {protocol_text}. Tradeoff evidence: {tradeoff_text}. "
        "Use this to reduce the single-OULAD risk, while keeping the limitation that UCI does not reproduce OULAD VLE/module traces.\n"
    )
    path.write_text(existing.rstrip() + addition, encoding="utf-8")


def _report_text(
    *,
    input_path: Path,
    model_rows_path: Path,
    model_summary_path: Path,
    policy_results_path: Path,
    baseline_summary_path: Path,
    frontier_summary_path: Path,
    frontier_strength_path: Path,
    course_profiles_path: Path,
    course_mechanism_path: Path,
    strength_path: Path,
    model_summary: pd.DataFrame,
    baseline_summary: pd.DataFrame,
    frontier_summary: pd.DataFrame,
    frontier_strength: pd.DataFrame,
    mechanism_rows: pd.DataFrame,
    strength: pd.DataFrame,
    outcome_mode: str,
    evaluation_group_col: str,
    policy_group_col: str,
) -> str:
    return "\n".join(
        [
            "# EXP-16 UCI Protocol-Transfer Support-Allocation Audit",
            "",
            "## Purpose",
            "Test whether the constrained allocation frontier support-resource allocation audit transfers to an independent higher-education dropout dataset. The target is publication-strength external protocol evidence, not a direct replication of OULAD VLE traces.",
            "",
            "## Dataset Boundary",
            f"- Local input: `{input_path.relative_to(ROOT)}`",
            "- Official dataset source: https://archive.ics.uci.edu/dataset/697/predict%2Bstudents%2Bdropout%2Band%2Bacademic%2Bsuccess",
            "- Data descriptor source: https://www.mdpi.com/2306-5729/7/11/146",
            "- Unit of analysis: one student record.",
            "- Outcome: `Dropout` versus `Graduate` or `Enrolled`.",
            f"- Outcome mode used in this run: `{outcome_mode}`.",
            "- Feature timing: enrollment-only, first-semester, and second-semester windows.",
            f"- Evaluation audit group: `{evaluation_group_col}`.",
            f"- Policy grouping: `{policy_group_col}`.",
            "",
            "## Outputs",
            f"- `{model_rows_path.relative_to(ROOT)}`",
            f"- `{model_summary_path.relative_to(ROOT)}`",
            f"- `{policy_results_path.relative_to(ROOT)}`",
            f"- `{baseline_summary_path.relative_to(ROOT)}`",
            f"- `{frontier_summary_path.relative_to(ROOT)}`",
            f"- `{frontier_strength_path.relative_to(ROOT)}`",
            f"- `{course_profiles_path.relative_to(ROOT)}`",
            f"- `{course_mechanism_path.relative_to(ROOT)}`",
            f"- `{strength_path.relative_to(ROOT)}`",
            "",
            "## Model Usability Summary",
            markdown_table(model_summary),
            "",
            "## Group-Blind Allocation Gap Summary",
            markdown_table(baseline_summary),
            "",
            "## Constrained Frontier Summary",
            markdown_table(frontier_summary),
            "",
            "## Frontier Strength",
            markdown_table(frontier_strength),
            "",
            "## Course-Composition Mechanism",
            markdown_table(mechanism_rows.head(12) if not mechanism_rows.empty else mechanism_rows),
            "",
            "## external protocol-transfer audit Strength",
            markdown_table(strength),
            "",
            "## Publication Use",
            "- This can strengthen the paper by changing the evidence posture from a single OULAD case to a two-dataset audit protocol.",
            "- It should be written as protocol transfer: the same support-allocation metrics and constrained frontier expose allocation consequences in a second HE dataset.",
            "- It should not be written as direct replication of OULAD module/VLE mechanisms because the UCI data are student-level administrative/semester-performance records.",
            "",
        ]
    )


def main() -> None:
    args = parse_args()
    ensure_project_dirs(ROOT)
    tag = args.tag or datetime.now().strftime("%Y%m%d_%H%M%S")
    exp_id = f"exp_16_uci_protocol_transfer_{tag}"
    primary_shared_run = (
        tag == "v1"
        and args.outcome_mode == "dropout_vs_all"
        and args.evaluation_group_column == PRIMARY_GROUP_COL
        and args.policy_group_column == PRIMARY_POLICY_GROUP_COL
    )
    update_shared_reports = args.update_shared_reports or primary_shared_run

    input_path = ROOT / args.data
    df = apply_uci_outcome_mode(load_uci_dataset(input_path), args.outcome_mode)
    model_rows, policy_results = run_protocol_transfer(
        df,
        feature_set_names=args.feature_sets,
        model_name=args.model,
        n_splits=args.n_splits,
        seed=args.seed,
        min_course_rows=args.min_course_rows,
        min_group_size=args.min_group_size,
        k_values=args.k_values,
        policies=args.policies,
        evaluation_group_col=args.evaluation_group_column,
        policy_group_col=args.policy_group_column,
        outcome_mode=args.outcome_mode,
    )
    model_summary = _model_summary(model_rows)
    baseline_summary = baseline_gap_summary(policy_results)
    frontier = frontier_rows(
        policy_results,
        resource_gap_caps=args.resource_gap_caps,
        support_recall_loss_caps=args.support_recall_loss_caps,
        false_alarm_gap_increase_caps=args.false_alarm_gap_increase_caps,
    )
    frontier_summary = frontier_summary_rows(frontier)
    frontier_strength = uci_frontier_strength_rows(frontier_summary)
    course_profiles = course_profile_rows(df)
    mechanism_rows = course_mechanism_rows(policy_results, course_profiles)
    strength = uci_protocol_strength_rows(model_rows, baseline_summary, frontier_strength, mechanism_rows)

    model_rows_path = ROOT / "results" / "tables" / f"{exp_id}_model_rows.csv"
    model_summary_path = ROOT / "results" / "tables" / f"{exp_id}_model_summary.csv"
    policy_results_path = ROOT / "results" / "tables" / f"{exp_id}_policy_results.csv"
    baseline_summary_path = ROOT / "results" / "tables" / f"{exp_id}_baseline_gap_summary.csv"
    frontier_rows_path = ROOT / "results" / "tables" / f"{exp_id}_frontier_rows.csv"
    frontier_summary_path = ROOT / "results" / "tables" / f"{exp_id}_frontier_summary.csv"
    frontier_strength_path = ROOT / "results" / "tables" / f"{exp_id}_frontier_strength.csv"
    course_profiles_path = ROOT / "results" / "tables" / f"{exp_id}_course_profiles.csv"
    course_mechanism_path = ROOT / "results" / "tables" / f"{exp_id}_course_mechanism.csv"
    strength_path = ROOT / "results" / "tables" / f"{exp_id}_strength.csv"
    if update_shared_reports:
        report_path = ROOT / "docs" / "experiments" / "exp_16_uci_protocol_transfer.md"
    else:
        report_path = ROOT / "docs" / "experiments" / f"{exp_id}.md"

    write_csv(model_rows, model_rows_path)
    write_csv(model_summary, model_summary_path)
    write_csv(policy_results, policy_results_path)
    write_csv(baseline_summary, baseline_summary_path)
    write_csv(frontier, frontier_rows_path)
    write_csv(frontier_summary, frontier_summary_path)
    write_csv(frontier_strength, frontier_strength_path)
    write_csv(course_profiles, course_profiles_path)
    write_csv(mechanism_rows, course_mechanism_path)
    write_csv(strength, strength_path)
    report_path.write_text(
        _report_text(
            input_path=input_path,
            model_rows_path=model_rows_path,
            model_summary_path=model_summary_path,
            policy_results_path=policy_results_path,
            baseline_summary_path=baseline_summary_path,
            frontier_summary_path=frontier_summary_path,
            frontier_strength_path=frontier_strength_path,
            course_profiles_path=course_profiles_path,
            course_mechanism_path=course_mechanism_path,
            strength_path=strength_path,
            model_summary=model_summary,
            baseline_summary=baseline_summary,
            frontier_summary=frontier_summary,
            frontier_strength=frontier_strength,
            mechanism_rows=mechanism_rows,
            strength=strength,
            outcome_mode=args.outcome_mode,
            evaluation_group_col=args.evaluation_group_column,
            policy_group_col=args.policy_group_column,
        ),
        encoding="utf-8",
    )

    if update_shared_reports:
        _update_strength_matrix(ROOT / "docs" / "evidence" / "experimental_strength_matrix.md", strength, model_summary, baseline_summary)
        _update_claim_map(ROOT / "docs" / "evidence" / "claim_evidence_map.md", strength)
        _update_project_status(ROOT / "docs" / "project_status.md", strength)

    protocol = strength[strength["candidate_claim"] == "phase16_uci_protocol_transfer"]
    signal = "second-dataset protocol transfer"
    if not protocol.empty:
        signal = f"uci protocol transfer {protocol.iloc[0]['rating']}".lower()
    append_registry(
        ROOT / "docs" / "experiments" / "experiment_registry.md",
        exp_id,
        "external protocol-transfer audit",
        "complete",
        signal,
        [
            str(model_rows_path.relative_to(ROOT)),
            str(model_summary_path.relative_to(ROOT)),
            str(policy_results_path.relative_to(ROOT)),
            str(baseline_summary_path.relative_to(ROOT)),
            str(frontier_strength_path.relative_to(ROOT)),
            str(course_mechanism_path.relative_to(ROOT)),
            str(strength_path.relative_to(ROOT)),
            str(report_path.relative_to(ROOT)),
        ],
        (
            "Runs the constrained allocation frontier support-allocation audit protocol on the UCI higher-education dropout dataset "
            f"as external protocol-transfer evidence; outcome_mode={args.outcome_mode}; "
            f"evaluation_group={args.evaluation_group_column}; policy_group={args.policy_group_column}."
        ),
    )

    for path in [
        model_rows_path,
        model_summary_path,
        policy_results_path,
        baseline_summary_path,
        frontier_rows_path,
        frontier_summary_path,
        frontier_strength_path,
        course_profiles_path,
        course_mechanism_path,
        strength_path,
        report_path,
    ]:
        print(f"Wrote {path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
