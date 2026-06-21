#!/usr/bin/env python3
"""Build a readable module-composition mechanism table for constrained allocation frontier."""

from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path
import sys
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data import ensure_project_dirs, write_csv
from src.registry import append_registry
from scripts.run_policy_allocation_stress_test import markdown_table
from scripts.run_resource_share_adjusted_composition import merge_summary_profiles


DEFAULT_MECHANISM_VARIABLES = [
    "prior_low_share",
    "he_or_pg_share",
    "prior_high_share",
    "lower_than_a_level_share",
    "a_level_share",
    "unsuccessful_rate",
    "withdrawal_rate",
    "assessments_due_by_window",
    "assessment_weight_due_by_window",
    "vle_coverage_rate_window",
    "vle_clicks_mean_window",
]
DEFAULT_OUTCOMES = ["mean_resource_share_gap", "mean_benefit_share_gap", "mean_resource_gap_minus_size_gap"]
PRIOR_EDUCATION_DRIVERS = {
    "prior_low_share",
    "he_or_pg_share",
    "prior_high_share",
    "lower_than_a_level_share",
    "a_level_share",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--summary",
        default="results/tables/exp_12_resource_share_module_composition_v1_summary.csv",
    )
    parser.add_argument(
        "--module-profiles",
        nargs="+",
        default=[
            "results/tables/exp_10_module_heterogeneity_label_sensitivity_unsuccessful_v1_module_profiles.csv",
            "results/tables/exp_10_module_heterogeneity_label_sensitivity_withdrawal_v1_module_profiles.csv",
        ],
    )
    parser.add_argument("--tag", default=None)
    return parser.parse_args()


def _fit_univariate(x: pd.Series, y: pd.Series) -> dict[str, float]:
    paired = pd.DataFrame({"x": x, "y": y}).replace([np.inf, -np.inf], np.nan).dropna()
    if len(paired) < 3 or paired["x"].nunique() < 2 or paired["y"].nunique() < 2:
        return {
            "n_rows": float(len(paired)),
            "intercept": float("nan"),
            "coefficient": float("nan"),
            "r_squared": float("nan"),
            "pearson_r": float("nan"),
            "mean_abs_residual": float("nan"),
        }
    x_values = paired["x"].astype(float).to_numpy()
    y_values = paired["y"].astype(float).to_numpy()
    design = np.column_stack([np.ones(len(x_values)), x_values])
    intercept, coefficient = np.linalg.lstsq(design, y_values, rcond=None)[0]
    fitted = design @ np.array([intercept, coefficient])
    residual = y_values - fitted
    ss_total = float(((y_values - y_values.mean()) ** 2).sum())
    ss_residual = float((residual**2).sum())
    r_squared = 1.0 - ss_residual / ss_total if ss_total > 0 else float("nan")
    return {
        "n_rows": float(len(paired)),
        "intercept": float(intercept),
        "coefficient": float(coefficient),
        "r_squared": float(r_squared),
        "pearson_r": float(np.corrcoef(x_values, y_values)[0, 1]),
        "mean_abs_residual": float(np.mean(np.abs(residual))),
    }


def _strength_label(r_squared: float) -> str:
    if pd.isna(r_squared):
        return "Reject"
    if r_squared >= 0.50:
        return "Strong"
    if r_squared >= 0.25:
        return "Medium"
    if r_squared >= 0.10:
        return "Weak"
    return "Negligible"


def _driver_family(variable: str) -> str:
    if variable in PRIOR_EDUCATION_DRIVERS:
        return "prior_education_composition"
    if variable in {"unsuccessful_rate", "withdrawal_rate"}:
        return "outcome_base_rate"
    if variable.startswith("assessment"):
        return "assessment_signal_availability"
    if variable.startswith("vle"):
        return "vle_signal_availability"
    return "other"


def mechanism_v2_rows(
    summary: pd.DataFrame,
    profiles: pd.DataFrame,
    mechanism_variables: list[str] | None = None,
    outcome_metrics: list[str] | None = None,
) -> pd.DataFrame:
    """Fit readable univariate module-composition mechanisms for allocation gaps."""
    if mechanism_variables is None:
        mechanism_variables = DEFAULT_MECHANISM_VARIABLES
    if outcome_metrics is None:
        outcome_metrics = DEFAULT_OUTCOMES
    merged = merge_summary_profiles(summary, profiles)
    if merged.empty:
        return pd.DataFrame()
    group_cols = [col for col in ["group_definition", "label"] if col in merged.columns]
    rows: list[dict[str, Any]] = []
    for keys, part in merged.groupby(group_cols, dropna=False):
        if not isinstance(keys, tuple):
            keys = (keys,)
        key_map = dict(zip(group_cols, keys))
        for outcome in outcome_metrics:
            if outcome not in part.columns:
                continue
            for variable in mechanism_variables:
                if variable not in part.columns:
                    continue
                fit = _fit_univariate(part[variable], part[outcome])
                coefficient = fit["coefficient"]
                rows.append(
                    {
                        **key_map,
                        "outcome_metric": outcome,
                        "mechanism_variable": variable,
                        "driver_family": _driver_family(variable),
                        "n_rows": int(fit["n_rows"]),
                        "intercept": fit["intercept"],
                        "coefficient": coefficient,
                        "r_squared": fit["r_squared"],
                        "pearson_r": fit["pearson_r"],
                        "mean_abs_residual": fit["mean_abs_residual"],
                        "direction": "positive"
                        if pd.notna(coefficient) and coefficient > 0
                        else "negative"
                        if pd.notna(coefficient) and coefficient < 0
                        else "",
                        "explanation_strength": _strength_label(fit["r_squared"]),
                    }
                )
    if not rows:
        return pd.DataFrame()
    sort_cols = group_cols + ["outcome_metric", "r_squared"]
    return pd.DataFrame(rows).sort_values(sort_cols, ascending=[True] * (len(sort_cols) - 1) + [False]).reset_index(drop=True)


def driver_summary_rows(rows: pd.DataFrame, top_n: int = 3) -> pd.DataFrame:
    """Keep the strongest readable drivers per group, label, and outcome."""
    if rows.empty:
        return pd.DataFrame()
    group_cols = [col for col in ["group_definition", "label", "outcome_metric"] if col in rows.columns]
    return (
        rows.dropna(subset=["r_squared"])
        .sort_values(group_cols + ["r_squared"], ascending=[True] * len(group_cols) + [False])
        .groupby(group_cols, dropna=False)
        .head(top_n)
        .reset_index(drop=True)
    )


def mechanism_v2_strength_rows(rows: pd.DataFrame) -> pd.DataFrame:
    """Rate whether module composition is strong enough to carry the constrained allocation frontier mechanism claim."""
    if rows.empty:
        return pd.DataFrame(
            [
                {
                    "candidate_claim": "phase15_module_composition_mechanism",
                    "rating": "Reject",
                    "evidence": "no_mechanism_rows",
                    "next_action": "Run mechanism_v2 after module composition summaries and profiles exist.",
                }
            ]
        )
    allocation_rows = rows[
        rows["outcome_metric"].isin(["mean_resource_share_gap", "mean_benefit_share_gap"])
    ].dropna(subset=["r_squared"])
    if allocation_rows.empty:
        rating = "Reject"
        evidence = "no_allocation_mechanism_rows"
    else:
        top = allocation_rows.sort_values("r_squared", ascending=False).iloc[0]
        top_r2 = float(top["r_squared"])
        rating = _strength_label(top_r2)
        evidence = (
            f"top_driver={top['mechanism_variable']}; family={top['driver_family']}; "
            f"outcome={top['outcome_metric']}; r2={top_r2:.3f}; direction={top['direction']}; "
            f"n_rows={int(top['n_rows'])}"
        )
    prior_rows = allocation_rows[allocation_rows["driver_family"] == "prior_education_composition"]
    if prior_rows.empty:
        prior_rating = "Reject"
        prior_evidence = "no_prior_education_driver"
    else:
        prior_top = prior_rows.sort_values("r_squared", ascending=False).iloc[0]
        prior_rating = _strength_label(float(prior_top["r_squared"]))
        prior_evidence = (
            f"top_prior_driver={prior_top['mechanism_variable']}; "
            f"outcome={prior_top['outcome_metric']}; r2={float(prior_top['r_squared']):.3f}; "
            f"direction={prior_top['direction']}"
        )
    return pd.DataFrame(
        [
            {
                "candidate_claim": "phase15_module_composition_mechanism",
                "rating": rating,
                "evidence": evidence,
                "next_action": "Use as the readable mechanism layer; avoid causal wording.",
            },
            {
                "candidate_claim": "phase15_prior_education_composition_driver",
                "rating": prior_rating,
                "evidence": prior_evidence,
                "next_action": "Use to explain which module-composition conditions make support allocation gaps larger.",
            },
        ]
    )


def _read_profiles(paths: list[str]) -> pd.DataFrame:
    frames = []
    for rel in paths:
        path = ROOT / rel
        if path.exists():
            frames.append(pd.read_csv(path))
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True).drop_duplicates(["heldout_module", "window"])


def _report_text(
    *,
    summary_path: Path,
    profile_paths: list[str],
    rows_path: Path,
    driver_path: Path,
    strength_path: Path,
    drivers: pd.DataFrame,
    strength: pd.DataFrame,
) -> str:
    lines = [
        "# EXP-15 Module-Composition Mechanism V2",
        "",
        "## Purpose",
        "Turn module-composition diagnostics into a readable mechanism table for support-resource and benefit-allocation gaps.",
        "",
        "## Inputs",
        f"- `{summary_path.relative_to(ROOT)}`",
        *[f"- `{path}`" for path in profile_paths],
        "",
        "## Outputs",
        f"- `{rows_path.relative_to(ROOT)}`",
        f"- `{driver_path.relative_to(ROOT)}`",
        f"- `{strength_path.relative_to(ROOT)}`",
        "",
        "## Top Driver Summary",
        markdown_table(drivers.head(18) if not drivers.empty else drivers),
        "",
        "## Strength Ratings",
    ]
    if strength.empty:
        lines.append("- No strength rows generated.")
    else:
        for _, row in strength.iterrows():
            lines.append(f"- `{row['candidate_claim']}` is {row['rating']}: {row['evidence']}.")
    lines.extend(
        [
            "",
            "## Interpretation Rule",
            "Strong composition drivers strengthen the deployment/module-composition mechanism. They do not justify causal claims that the model independently creates the boundary.",
            "",
            "## Current Contribution Use",
            "This table should make the paper's boundary language readable: support-resource gaps are largest under identifiable module-composition and signal-availability conditions.",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> None:
    args = parse_args()
    ensure_project_dirs(ROOT)
    tag = args.tag or datetime.now().strftime("%Y%m%d_%H%M%S")
    exp_id = f"exp_15_module_composition_mechanism_v2_{tag}"

    summary_path = ROOT / args.summary
    summary = pd.read_csv(summary_path)
    profiles = _read_profiles(args.module_profiles)
    rows = mechanism_v2_rows(summary, profiles)
    drivers = driver_summary_rows(rows)
    strength = mechanism_v2_strength_rows(rows)

    rows_path = ROOT / "results" / "tables" / f"{exp_id}_rows.csv"
    driver_path = ROOT / "results" / "tables" / f"{exp_id}_driver_summary.csv"
    strength_path = ROOT / "results" / "tables" / f"{exp_id}_strength.csv"
    report_path = ROOT / "docs" / "experiments" / "exp_15_module_composition_mechanism_v2.md"

    write_csv(rows, rows_path)
    write_csv(drivers, driver_path)
    write_csv(strength, strength_path)
    report_path.write_text(
        _report_text(
            summary_path=summary_path,
            profile_paths=args.module_profiles,
            rows_path=rows_path,
            driver_path=driver_path,
            strength_path=strength_path,
            drivers=drivers,
            strength=strength,
        ),
        encoding="utf-8",
    )

    signal = "module composition mechanism"
    mechanism = strength[strength["candidate_claim"] == "phase15_module_composition_mechanism"]
    if not mechanism.empty and mechanism.iloc[0]["rating"] == "Strong":
        signal = "strong module composition mechanism"
    append_registry(
        ROOT / "docs" / "experiments" / "experiment_registry.md",
        exp_id,
        "constrained allocation frontier",
        "complete",
        signal,
        [
            str(rows_path.relative_to(ROOT)),
            str(driver_path.relative_to(ROOT)),
            str(strength_path.relative_to(ROOT)),
            str(report_path.relative_to(ROOT)),
        ],
        "Summarizes module-composition and signal-availability drivers of support-resource and benefit-allocation gaps.",
    )
    print(f"Wrote {rows_path.relative_to(ROOT)}")
    print(f"Wrote {driver_path.relative_to(ROOT)}")
    print(f"Wrote {strength_path.relative_to(ROOT)}")
    print(f"Wrote {report_path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
