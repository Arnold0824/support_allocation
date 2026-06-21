"""Feature engineering for OULAD student-course prediction tasks."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Iterable

import numpy as np
import pandas as pd

from src.data import KEYS, add_outcome_labels, load_oulad_tables


SENSITIVE_ATTRIBUTES = ["gender", "disability", "imd_band"]
SOCIAL_PROXY_ATTRIBUTES = [
    "region",
    "highest_education",
    "age_band",
    "num_of_prev_attempts",
    "studied_credits",
]
LEAKAGE_COLUMNS = ["date_unregistration"]


def imd_bucket(value) -> str:
    if pd.isna(value):
        return "imd_missing"
    text = str(value)
    if text in {"0-10%", "10-20", "20-30%"}:
        return "imd_low_0_30"
    if text in {"70-80%", "80-90%", "90-100%"}:
        return "imd_high_70_100"
    return "imd_mid_30_70"


def prior_education_bucket(value) -> str:
    if value in {"No Formal quals", "Lower Than A Level"}:
        return "prior_low"
    if value in {"HE Qualification", "Post Graduate Qualification"}:
        return "prior_high"
    return "prior_mid"


def education_safe_group(value) -> str:
    """Merge sparse highest-education categories for subgroup robustness checks."""
    if value in {"No Formal quals", "Lower Than A Level"}:
        return "lower_or_no_formal"
    if value in {"HE Qualification", "Post Graduate Qualification"}:
        return "higher_or_postgraduate"
    return "a_level"


def age_bucket(value) -> str:
    if value in {"35-55", "55<="}:
        return "age_35_plus"
    return "age_0_35"


def _vle_aggregates(student_vle: pd.DataFrame, windows: Iterable[int]) -> pd.DataFrame:
    pieces = []
    for cutoff in windows:
        part = student_vle[student_vle["date"] <= cutoff]
        agg = (
            part.groupby(KEYS)
            .agg(
                **{
                    f"vle_clicks_d{cutoff}": ("sum_click", "sum"),
                    f"vle_active_days_d{cutoff}": ("date", "nunique"),
                    f"vle_resources_d{cutoff}": ("id_site", "nunique"),
                }
            )
            .reset_index()
        )
        pieces.append(agg)
    if not pieces:
        return pd.DataFrame(columns=KEYS)
    out = pieces[0]
    for piece in pieces[1:]:
        out = out.merge(piece, on=KEYS, how="outer")
    return out.fillna(0)


def _assessment_aggregates(
    student_assessment: pd.DataFrame,
    assessments: pd.DataFrame,
    windows: Iterable[int],
) -> pd.DataFrame:
    merged = student_assessment.merge(
        assessments[["id_assessment", "code_module", "code_presentation", "assessment_type", "date", "weight"]],
        on="id_assessment",
        how="left",
    )
    pieces = []
    for cutoff in windows:
        early = merged[merged["date"].notna() & (merged["date"] <= cutoff)].copy()
        early[f"ass_lateness_d{cutoff}"] = early["date_submitted"] - early["date"]
        early[f"ass_weighted_score_d{cutoff}"] = early["score"] * early["weight"] / 100.0
        agg = (
            early.groupby(KEYS)
            .agg(
                **{
                    f"ass_submitted_d{cutoff}": ("id_assessment", "count"),
                    f"ass_score_mean_d{cutoff}": ("score", "mean"),
                    f"ass_lateness_mean_d{cutoff}": (f"ass_lateness_d{cutoff}", "mean"),
                    f"ass_weighted_score_sum_d{cutoff}": (f"ass_weighted_score_d{cutoff}", "sum"),
                }
            )
            .reset_index()
        )
        pieces.append(agg)
    if not pieces:
        return pd.DataFrame(columns=KEYS)
    out = pieces[0]
    for piece in pieces[1:]:
        out = out.merge(piece, on=KEYS, how="outer")
    return out.fillna(0)


def build_student_course_dataset(
    data_dir: str | Path = "OULAD",
    vle_windows: Iterable[int] = (0, 30, 60, 90),
    assessment_windows: Iterable[int] = (60, 90),
) -> pd.DataFrame:
    """Create one row per student-module-presentation with engineered features."""
    tables = load_oulad_tables(data_dir)
    info = add_outcome_labels(tables["studentInfo"])
    info["imd_bucket"] = info["imd_band"].map(imd_bucket)
    info["prior_education_bucket"] = info["highest_education"].map(prior_education_bucket)
    info["education_safe_group"] = info["highest_education"].map(education_safe_group)
    info["age_bucket"] = info["age_band"].map(age_bucket)

    registration = tables["studentRegistration"][KEYS + ["date_registration"]].copy()
    vle = _vle_aggregates(tables["studentVle"], vle_windows)
    assessments = _assessment_aggregates(tables["studentAssessment"], tables["assessments"], assessment_windows)

    df = info.merge(registration, on=KEYS, how="left").merge(vle, on=KEYS, how="left").merge(assessments, on=KEYS, how="left")
    engineered = [c for c in df.columns if c.startswith(("vle_", "ass_"))]
    df[engineered] = df[engineered].fillna(0)
    return df


def behavior_feature_columns(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if c.startswith(("vle_", "ass_"))]


def make_feature_sets(df: pd.DataFrame) -> Dict[str, list[str]]:
    """Define feature groups used by the project protocol."""
    base = [
        "code_module",
        "code_presentation",
        "gender",
        "region",
        "highest_education",
        "imd_band",
        "age_band",
        "disability",
        "num_of_prev_attempts",
        "studied_credits",
        "date_registration",
    ]
    behavior = behavior_feature_columns(df)
    full = [c for c in base + behavior if c in df.columns and c not in LEAKAGE_COLUMNS]
    sensitive_removed = [c for c in full if c not in SENSITIVE_ATTRIBUTES]
    proxy_controlled = [
        c
        for c in full
        if c not in set(SENSITIVE_ATTRIBUTES + SOCIAL_PROXY_ATTRIBUTES)
    ]
    behavior_only = [c for c in ["code_module", "code_presentation"] + behavior if c in df.columns]
    behavior_plus_registration = behavior_only + [c for c in ["date_registration"] if c in df.columns]
    return {
        "full": full,
        "sensitive_removed": sensitive_removed,
        "proxy_controlled": proxy_controlled,
        "behavior_only": behavior_only,
        "behavior_plus_registration": behavior_plus_registration,
    }


def label_column(label: str) -> str:
    mapping = {
        "unsuccessful": "y_unsuccessful",
        "withdrawal": "y_withdrawal",
        "fail_only": "y_fail_only",
    }
    if label not in mapping:
        raise KeyError(f"Unknown label {label}; expected one of {sorted(mapping)}")
    return mapping[label]


def proxy_targets(df: pd.DataFrame) -> Dict[str, pd.Series]:
    """Binary sensitive/quasi-sensitive targets for proxy leakage diagnostics."""
    return {
        "disability_Y": (df["disability"] == "Y").astype(int),
        "imd_low_0_30_vs_high_70_100": df["imd_band"].map(
            lambda x: np.nan
            if pd.isna(x) or str(x) not in {"0-10%", "10-20", "20-30%", "70-80%", "80-90%", "90-100%"}
            else int(str(x) in {"0-10%", "10-20", "20-30%"})
        ),
        "prior_education_low": df["highest_education"].map(
            lambda x: int(x in {"No Formal quals", "Lower Than A Level"})
        ),
        "age_35plus": df["age_band"].map(lambda x: int(x in {"35-55", "55<="})),
    }
