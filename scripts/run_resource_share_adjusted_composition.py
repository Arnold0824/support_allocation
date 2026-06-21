#!/usr/bin/env python3
"""Stratified and composition-adjusted diagnostics for resource-share boundaries."""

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


COMPOSITION_VARIABLES = [
    "prior_low_share",
    "prior_high_share",
    "a_level_share",
    "lower_than_a_level_share",
    "he_or_pg_share",
    "unsuccessful_rate",
    "withdrawal_rate",
    "fail_only_rate",
    "assessments_due_by_window",
    "assessment_weight_due_by_window",
    "vle_coverage_rate_window",
    "vle_clicks_mean_window",
    "vle_active_days_mean_window",
]
PRIOR_EDUCATION_VARIABLES = [
    "prior_low_share",
    "prior_high_share",
    "lower_than_a_level_share",
    "he_or_pg_share",
    "a_level_share",
]
OUTCOME_METRICS = [
    "mean_resource_share_gap",
    "mean_benefit_share_gap",
    "mean_resource_gap_minus_size_gap",
    "share_resource_exceeds_size_by_5pp",
]
WINDOW_PREFIXES = {
    "assessments_due_by_window": "assessments_due_by",
    "assessment_weight_due_by_window": "assessment_weight_due_by",
    "vle_coverage_rate_window": "vle_coverage_rate",
    "vle_clicks_mean_window": "vle_clicks_mean",
    "vle_active_days_mean_window": "vle_active_days_mean",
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


def _value_for_window(row: pd.Series, prefix: str) -> float:
    try:
        window = int(row["window"])
    except (TypeError, ValueError):
        return float("nan")
    col = f"{prefix}_d{window}"
    if col not in row.index or pd.isna(row[col]):
        return float("nan")
    return float(row[col])


def normalize_module_profiles(profiles: pd.DataFrame) -> pd.DataFrame:
    """Add window-specific profile columns without overwriting existing values."""
    if profiles.empty:
        return profiles.copy()
    work = profiles.copy()
    for target, prefix in WINDOW_PREFIXES.items():
        if target not in work.columns or work[target].isna().all():
            work[target] = work.apply(lambda row, prefix=prefix: _value_for_window(row, prefix), axis=1)
    return work


def merge_summary_profiles(summary: pd.DataFrame, profiles: pd.DataFrame) -> pd.DataFrame:
    """Merge module/window allocation summaries with module composition profiles."""
    if summary.empty or profiles.empty:
        return pd.DataFrame()
    normalized = normalize_module_profiles(profiles)
    profile_cols = ["heldout_module", "window"] + [col for col in COMPOSITION_VARIABLES if col in normalized.columns]
    profile_part = normalized[profile_cols].drop_duplicates(["heldout_module", "window"])
    return summary.merge(profile_part, on=["heldout_module", "window"], how="left")


def _as_bool_mean(values: pd.Series) -> float:
    if values.empty:
        return float("nan")
    if values.dtype == bool:
        return float(values.mean())
    normalized = values.astype(str).str.lower().map({"true": True, "false": False, "1": True, "0": False})
    if normalized.notna().any():
        return float(normalized.dropna().mean())
    return float(values.astype(bool).mean())


def composition_stratified_rows(
    summary: pd.DataFrame,
    profiles: pd.DataFrame,
    stratify_variables: list[str] | None = None,
) -> pd.DataFrame:
    """Summarize allocation boundaries separately for low/high composition strata."""
    if stratify_variables is None:
        stratify_variables = ["prior_low_share", "prior_high_share"]
    merged = merge_summary_profiles(summary, profiles)
    if merged.empty:
        return pd.DataFrame()

    rows: list[dict[str, Any]] = []
    for variable in stratify_variables:
        if variable not in merged.columns:
            continue
        unique_values = merged[["heldout_module", "window", variable]].drop_duplicates().dropna()
        if unique_values.empty:
            continue
        median_value = float(unique_values[variable].median())
        work = merged.dropna(subset=[variable]).copy()
        work["stratum"] = np.where(work[variable].astype(float) <= median_value, "lower_half", "upper_half")
        group_cols = ["group_definition", "label", "stratum"] if "label" in work.columns else ["group_definition", "stratum"]
        for keys, part in work.groupby(group_cols, dropna=False):
            key_map = dict(zip(group_cols, keys if isinstance(keys, tuple) else (keys,)))
            rows.append(
                {
                    **key_map,
                    "stratify_variable": variable,
                    "stratum_cutpoint": median_value,
                    "n_rows": int(len(part)),
                    "modules": int(part["heldout_module"].nunique()) if "heldout_module" in part.columns else 0,
                    "windows": int(part["window"].nunique()) if "window" in part.columns else 0,
                    "composition_mean": float(part[variable].mean()),
                    "composition_min": float(part[variable].min()),
                    "composition_max": float(part[variable].max()),
                    "mean_resource_share_gap": float(part["mean_resource_share_gap"].mean()),
                    "mean_benefit_share_gap": float(part["mean_benefit_share_gap"].mean()),
                    "mean_resource_gap_minus_size_gap": float(part["mean_resource_gap_minus_size_gap"].mean()),
                    "resource_exceeds_size_share": float(part["share_resource_exceeds_size_by_5pp"].mean()),
                    "benefit_stable_share": _as_bool_mean(part["benefit_boundary_stable"]),
                    "non_size_signal_share": _as_bool_mean(part["non_size_signal_present"]),
                    "size_artifact_share": _as_bool_mean(part["size_artifact_risk"]),
                }
            )
    if not rows:
        return pd.DataFrame()
    sort_cols = ["group_definition", "label", "stratify_variable", "stratum"]
    present_sort_cols = [col for col in sort_cols if col in rows[0]]
    return pd.DataFrame(rows).sort_values(present_sort_cols).reset_index(drop=True)


def _fit_univariate(x: pd.Series, y: pd.Series) -> dict[str, float]:
    paired = pd.DataFrame({"x": x, "y": y}).replace([np.inf, -np.inf], np.nan).dropna()
    if len(paired) < 3 or paired["x"].nunique() < 2 or paired["y"].nunique() < 2:
        return {
            "n_rows": float(len(paired)),
            "intercept": float("nan"),
            "coefficient": float("nan"),
            "r_squared": float("nan"),
            "pearson_r": float("nan"),
            "residual_sd": float("nan"),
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
    pearson_r = float(np.corrcoef(x_values, y_values)[0, 1])
    return {
        "n_rows": float(len(paired)),
        "intercept": float(intercept),
        "coefficient": float(coefficient),
        "r_squared": float(r_squared),
        "pearson_r": pearson_r,
        "residual_sd": float(np.std(residual, ddof=1)) if len(residual) > 1 else 0.0,
        "mean_abs_residual": float(np.mean(np.abs(residual))),
    }


def _explanation_strength(r_squared: float) -> str:
    if pd.isna(r_squared):
        return "Reject"
    if r_squared >= 0.50:
        return "Strong"
    if r_squared >= 0.25:
        return "Medium"
    if r_squared >= 0.10:
        return "Weak"
    return "Negligible"


def composition_explanation_rows(
    summary: pd.DataFrame,
    profiles: pd.DataFrame,
    mechanism_variables: list[str] | None = None,
    outcome_metrics: list[str] | None = None,
) -> pd.DataFrame:
    """Fit univariate composition explanations for each allocation outcome metric."""
    if mechanism_variables is None:
        mechanism_variables = COMPOSITION_VARIABLES
    if outcome_metrics is None:
        outcome_metrics = OUTCOME_METRICS
    merged = merge_summary_profiles(summary, profiles)
    if merged.empty:
        return pd.DataFrame()

    rows: list[dict[str, Any]] = []
    for group_definition, part in merged.groupby("group_definition", dropna=False):
        for outcome_metric in outcome_metrics:
            if outcome_metric not in part.columns:
                continue
            for variable in mechanism_variables:
                if variable not in part.columns:
                    continue
                fit = _fit_univariate(part[variable], part[outcome_metric])
                rows.append(
                    {
                        "group_definition": group_definition,
                        "outcome_metric": outcome_metric,
                        "mechanism_variable": variable,
                        "n_rows": int(fit["n_rows"]),
                        "intercept": fit["intercept"],
                        "coefficient": fit["coefficient"],
                        "r_squared": fit["r_squared"],
                        "pearson_r": fit["pearson_r"],
                        "residual_sd": fit["residual_sd"],
                        "mean_abs_residual": fit["mean_abs_residual"],
                        "direction": "positive"
                        if pd.notna(fit["coefficient"]) and fit["coefficient"] > 0
                        else "negative"
                        if pd.notna(fit["coefficient"]) and fit["coefficient"] < 0
                        else "",
                        "explanation_strength": _explanation_strength(fit["r_squared"]),
                    }
                )
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows).sort_values(
        ["group_definition", "outcome_metric", "r_squared"],
        ascending=[True, True, False],
    ).reset_index(drop=True)


def top_explanation_rows(explanations: pd.DataFrame, top_n: int = 5) -> pd.DataFrame:
    if explanations.empty:
        return pd.DataFrame()
    return (
        explanations.dropna(subset=["r_squared"])
        .sort_values(["group_definition", "outcome_metric", "r_squared"], ascending=[True, True, False])
        .groupby(["group_definition", "outcome_metric"], dropna=False)
        .head(top_n)
        .reset_index(drop=True)
    )


def adjusted_residual_summary_rows(summary: pd.DataFrame, profiles: pd.DataFrame, top_explanations: pd.DataFrame) -> pd.DataFrame:
    """Summarize residual variation after the strongest single composition explanation."""
    merged = merge_summary_profiles(summary, profiles)
    if merged.empty or top_explanations.empty:
        return pd.DataFrame()
    rows: list[dict[str, Any]] = []
    top_one = top_explanations.groupby(["group_definition", "outcome_metric"], dropna=False).head(1)
    for _, explanation in top_one.iterrows():
        group_definition = explanation["group_definition"]
        outcome_metric = explanation["outcome_metric"]
        variable = explanation["mechanism_variable"]
        part = merged[merged["group_definition"] == group_definition]
        if outcome_metric not in part.columns or variable not in part.columns:
            continue
        paired = pd.DataFrame(
            {
                "x": part[variable],
                "y": part[outcome_metric],
            }
        ).replace([np.inf, -np.inf], np.nan).dropna()
        if len(paired) < 3 or paired["x"].nunique() < 2 or paired["y"].nunique() < 2:
            continue
        x_values = paired["x"].astype(float).to_numpy()
        y_values = paired["y"].astype(float).to_numpy()
        design = np.column_stack([np.ones(len(x_values)), x_values])
        intercept, coefficient = np.linalg.lstsq(design, y_values, rcond=None)[0]
        residual = y_values - (design @ np.array([intercept, coefficient]))
        observed_sd = float(np.std(y_values, ddof=1))
        residual_sd = float(np.std(residual, ddof=1))
        rows.append(
            {
                "group_definition": group_definition,
                "outcome_metric": outcome_metric,
                "top_mechanism_variable": variable,
                "n_rows": int(len(paired)),
                "r_squared": float(explanation["r_squared"]),
                "observed_sd": observed_sd,
                "residual_sd": residual_sd,
                "residual_sd_ratio": residual_sd / observed_sd if observed_sd > 0 else float("nan"),
                "mean_abs_residual": float(np.mean(np.abs(residual))),
                "max_abs_residual": float(np.max(np.abs(residual))),
            }
        )
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows).sort_values(["group_definition", "outcome_metric"]).reset_index(drop=True)


def adjusted_strength_rows(stratified: pd.DataFrame, explanations: pd.DataFrame) -> pd.DataFrame:
    """Rate whether boundaries persist after composition stratification and whether composition explains magnitude."""
    group_definitions = sorted(
        set(stratified["group_definition"].dropna().astype(str)) | set(explanations["group_definition"].dropna().astype(str))
    )
    rows: list[dict[str, str]] = []
    for group_definition in group_definitions:
        prior_rows = stratified[
            (stratified["group_definition"].astype(str) == group_definition)
            & (stratified["stratify_variable"] == "prior_low_share")
        ]
        if prior_rows.empty:
            persistence_rating = "Reject"
            persistence_evidence = "prior_low_strata_missing"
            non_size_rating = "Reject"
            non_size_evidence = "prior_low_strata_missing"
        else:
            min_benefit_stable = float(prior_rows["benefit_stable_share"].min())
            min_resource_gap = float(prior_rows["mean_resource_share_gap"].min())
            min_non_size = float(prior_rows["non_size_signal_share"].min())
            max_size_risk = float(prior_rows["size_artifact_share"].max())
            min_modules = int(prior_rows["modules"].min())
            strata_count = int(len(prior_rows))
            persistence_rating = (
                "Strong"
                if strata_count >= 4 and min_benefit_stable >= 0.75 and min_resource_gap >= 0.20 and min_modules >= 3
                else "Medium"
                if min_benefit_stable >= 0.50 and min_resource_gap >= 0.10
                else "Weak"
            )
            persistence_evidence = (
                f"prior_low_strata={strata_count}; min_benefit_stable_share={min_benefit_stable:.3f}; "
                f"min_resource_share_gap={min_resource_gap:.3f}; min_modules={min_modules}"
            )
            non_size_rating = (
                "Strong"
                if min_non_size >= 0.75 and max_size_risk < 0.50
                else "Medium"
                if min_non_size >= 0.50
                else "Weak"
            )
            non_size_evidence = (
                f"prior_low_strata={strata_count}; min_non_size_signal_share={min_non_size:.3f}; "
                f"max_size_artifact_share={max_size_risk:.3f}"
            )

        allocation_explanations = explanations[
            (explanations["group_definition"].astype(str) == group_definition)
            & (explanations["outcome_metric"].isin(["mean_resource_share_gap", "mean_benefit_share_gap"]))
            & (explanations["mechanism_variable"].isin(PRIOR_EDUCATION_VARIABLES))
        ].dropna(subset=["r_squared"])
        if allocation_explanations.empty:
            explanation_rating = "Reject"
            explanation_evidence = "prior_education_explanations_missing"
        else:
            top = allocation_explanations.sort_values("r_squared", ascending=False).iloc[0]
            top_r2 = float(top["r_squared"])
            explanation_rating = _explanation_strength(top_r2)
            explanation_evidence = (
                f"top_prior_education_r2={top_r2:.3f}; "
                f"outcome={top['outcome_metric']}; variable={top['mechanism_variable']}; "
                f"direction={top['direction']}"
            )

        clean_rating = "Weak"
        if non_size_rating == "Strong" and explanation_rating not in {"Strong", "Medium"}:
            clean_rating = "Strong"
        elif non_size_rating in {"Strong", "Medium"}:
            clean_rating = "Medium"
        clean_evidence = f"{non_size_evidence}; {explanation_evidence}"

        rows.extend(
            [
                {
                    "candidate_claim": f"resource_benefit_boundary_persists_after_prior_low_stratification_{group_definition}",
                    "rating": persistence_rating,
                    "evidence": persistence_evidence,
                    "next_action": "If Strong, keep allocation boundary as a candidate; if not, downgrade to composition-specific evidence.",
                },
                {
                    "candidate_claim": f"prior_education_composition_explains_allocation_magnitude_{group_definition}",
                    "rating": explanation_rating,
                    "evidence": explanation_evidence,
                    "next_action": "Treat as mechanism or alternative explanation, not causal proof.",
                },
                {
                    "candidate_claim": f"clean_non_size_mechanism_after_composition_{group_definition}",
                    "rating": clean_rating,
                    "evidence": clean_evidence,
                    "next_action": "Use only if size-risk and composition-risk are both weak; otherwise keep as bounded mechanism evidence.",
                },
            ]
        )
    return pd.DataFrame(rows).sort_values("candidate_claim").reset_index(drop=True)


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
    stratified_path: Path,
    explanations_path: Path,
    top_explanations_path: Path,
    residual_path: Path,
    strength_path: Path,
    strength: pd.DataFrame,
    top_explanations: pd.DataFrame,
    stratified: pd.DataFrame,
) -> str:
    lines = [
        "# EXP-12 Resource-Share Adjusted Composition Diagnostics",
        "",
        "## Purpose",
        "Test whether resource-share and benefit-allocation boundaries survive prior-education composition stratification, and whether module composition explains allocation-gap magnitude.",
        "",
        "## Inputs",
        f"- `{summary_path.relative_to(ROOT)}`",
        *[f"- `{path}`" for path in profile_paths],
        "",
        "## Outputs",
        f"- `{stratified_path.relative_to(ROOT)}`",
        f"- `{explanations_path.relative_to(ROOT)}`",
        f"- `{top_explanations_path.relative_to(ROOT)}`",
        f"- `{residual_path.relative_to(ROOT)}`",
        f"- `{strength_path.relative_to(ROOT)}`",
        "",
        "## Interpretation Rule",
        "A boundary can remain useful only if it persists in both low and high prior-education-composition strata. A high composition R-squared strengthens the mechanism story but weakens any claim that the model independently creates the boundary.",
        "",
        "## Strength Ratings",
    ]
    if strength.empty:
        lines.append("- No strength rows generated.")
    else:
        for _, row in strength.iterrows():
            lines.append(f"- `{row['candidate_claim']}` is {row['rating']}: {row['evidence']}.")

    prior_strata = stratified[stratified["stratify_variable"] == "prior_low_share"] if not stratified.empty else pd.DataFrame()
    if not prior_strata.empty:
        lines.extend(["", "## Prior-Low Stratification Snapshot"])
        for _, row in prior_strata.head(12).iterrows():
            lines.append(
                f"- `{row['group_definition']}` `{row['label']}` `{row['stratum']}`: "
                f"resource_gap={float(row['mean_resource_share_gap']):.3f}, "
                f"benefit_stable={float(row['benefit_stable_share']):.3f}, "
                f"non_size={float(row['non_size_signal_share']):.3f}, "
                f"size_risk={float(row['size_artifact_share']):.3f}."
            )

    if not top_explanations.empty:
        lines.extend(["", "## Top Composition Explanations"])
        for _, row in top_explanations.head(15).iterrows():
            lines.append(
                f"- `{row['group_definition']}` `{row['outcome_metric']}`: "
                f"`{row['mechanism_variable']}` R2={float(row['r_squared']):.3f}, "
                f"coef={float(row['coefficient']):.3f}, {row['explanation_strength']}."
            )

    lines.extend(
        [
            "",
            "## Current Interpretation",
            "Benefit-allocation boundaries that persist in both prior-low strata are stronger than a single pooled result. However, strong prior-education composition explanations mean the defensible wording should emphasize module social-composition and deployment-boundary mechanisms, not a clean model-only unfairness claim.",
            "",
            "## Next Step",
            "If the adjusted evidence remains strong enough, test whether the same conclusion survives feature-set and policy-repair alternatives. If composition explains most magnitude, downgrade clean non-size claims and use this as mechanism evidence.",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> None:
    args = parse_args()
    ensure_project_dirs(ROOT)
    tag = args.tag or datetime.now().strftime("%Y%m%d_%H%M%S")
    exp_id = f"exp_12_resource_share_adjusted_composition_{tag}"

    summary_path = ROOT / args.summary
    summary = pd.read_csv(summary_path)
    profiles = _read_profiles(args.module_profiles)

    stratified = composition_stratified_rows(summary, profiles, ["prior_low_share", "prior_high_share"])
    explanations = composition_explanation_rows(summary, profiles)
    top_explanations = top_explanation_rows(explanations)
    residual = adjusted_residual_summary_rows(summary, profiles, top_explanations)
    strength = adjusted_strength_rows(stratified, explanations)

    table_dir = ROOT / "results" / "tables"
    stratified_path = table_dir / f"{exp_id}_stratified.csv"
    explanations_path = table_dir / f"{exp_id}_composition_explanations.csv"
    top_explanations_path = table_dir / f"{exp_id}_top_composition_explanations.csv"
    residual_path = table_dir / f"{exp_id}_adjusted_residual_summary.csv"
    strength_path = table_dir / f"{exp_id}_strength.csv"
    write_csv(stratified, stratified_path)
    write_csv(explanations, explanations_path)
    write_csv(top_explanations, top_explanations_path)
    write_csv(residual, residual_path)
    write_csv(strength, strength_path)

    report_path = ROOT / "docs" / "experiments" / "exp_12_resource_share_adjusted_composition.md"
    report_path.write_text(
        _report_text(
            summary_path=summary_path,
            profile_paths=args.module_profiles,
            stratified_path=stratified_path,
            explanations_path=explanations_path,
            top_explanations_path=top_explanations_path,
            residual_path=residual_path,
            strength_path=strength_path,
            strength=strength,
            top_explanations=top_explanations,
            stratified=stratified,
        ),
        encoding="utf-8",
    )

    append_registry(
        ROOT / "docs" / "experiments" / "experiment_registry.md",
        exp_id,
        "resource-share diagnostics audit",
        "complete",
        "composition-adjusted mechanism",
        [
            str(stratified_path.relative_to(ROOT)),
            str(explanations_path.relative_to(ROOT)),
            str(top_explanations_path.relative_to(ROOT)),
            str(residual_path.relative_to(ROOT)),
            str(strength_path.relative_to(ROOT)),
            str(report_path.relative_to(ROOT)),
        ],
        "Tests whether allocation boundaries survive prior-education composition stratification and whether composition explains allocation-gap magnitude.",
    )

    print(f"Wrote {stratified_path.relative_to(ROOT)}")
    print(f"Wrote {explanations_path.relative_to(ROOT)}")
    print(f"Wrote {top_explanations_path.relative_to(ROOT)}")
    print(f"Wrote {residual_path.relative_to(ROOT)}")
    print(f"Wrote {strength_path.relative_to(ROOT)}")
    print(f"Wrote {report_path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
