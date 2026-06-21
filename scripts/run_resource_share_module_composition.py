#!/usr/bin/env python3
"""Diagnose module/window/composition stability for resource-share boundaries."""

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


GROUP_KEYS = ["group_definition", "label", "window", "heldout_module"]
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
OUTCOME_METRICS = [
    "mean_resource_share_gap",
    "mean_benefit_share_gap",
    "mean_resource_gap_minus_size_gap",
    "share_resource_exceeds_size_by_5pp",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mechanism-rows", default="results/tables/exp_12_resource_share_mechanism_v1_rows.csv")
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


def module_window_summary_rows(rows: pd.DataFrame) -> pd.DataFrame:
    """Summarize allocation boundaries by group definition, label, module, and window."""
    if rows.empty:
        return pd.DataFrame()
    out_rows: list[dict[str, Any]] = []
    for keys, part in rows.groupby(GROUP_KEYS, dropna=False):
        key_map = dict(zip(GROUP_KEYS, keys))
        benefit_high = part["benefit_gap_high"].astype(bool)
        exceeds_size = part["resource_exceeds_size_by_5pp"].astype(bool)
        resource_largest = part["resource_max_is_largest_group"].astype(bool)
        resource_selected = part["resource_max_is_highest_selected_rate"].astype(bool)
        out_rows.append(
            {
                **key_map,
                "n_settings": int(len(part)),
                "feature_sets": int(part["feature_set"].nunique()) if "feature_set" in part.columns else 0,
                "k_values": int(part["k"].nunique()) if "k" in part.columns else 0,
                "mean_resource_share_gap": float(part["resource_share_gap"].mean()),
                "mean_benefit_share_gap": float(part["benefit_share_gap"].mean()),
                "mean_resource_gap_minus_size_gap": float(part["resource_gap_minus_size_gap"].mean()),
                "mean_group_size_share_gap": float(part["group_size_share_gap"].mean()),
                "mean_selected_rate_gap": float(part["selected_rate_gap"].mean()),
                "mean_base_rate_gap": float(part["base_rate_gap"].mean()),
                "share_benefit_gap_high": float(benefit_high.mean()),
                "share_resource_exceeds_size_by_5pp": float(exceeds_size.mean()),
                "share_resource_max_largest_group": float(resource_largest.mean()),
                "share_resource_max_highest_selected_rate": float(resource_selected.mean()),
                "benefit_boundary_stable": bool(part["benefit_share_gap"].mean() >= 0.10 and benefit_high.mean() >= 0.75),
                "non_size_signal_present": bool(exceeds_size.mean() >= 0.50 or part["resource_gap_minus_size_gap"].mean() >= 0.05),
                "size_artifact_risk": bool(resource_largest.mean() >= 0.75),
            }
        )
    return pd.DataFrame(out_rows).sort_values(GROUP_KEYS).reset_index(drop=True)


def _value_for_window(row: pd.Series, prefix: str) -> float:
    window = int(row["window"])
    col = f"{prefix}_d{window}"
    if col in row.index:
        return float(row[col])
    return float("nan")


def normalize_module_profiles(profiles: pd.DataFrame) -> pd.DataFrame:
    """Create row-wise mechanism variables whose source columns depend on window."""
    if profiles.empty:
        return profiles
    work = profiles.copy()
    work["assessments_due_by_window"] = work.apply(lambda row: _value_for_window(row, "assessments_due_by"), axis=1)
    work["assessment_weight_due_by_window"] = work.apply(
        lambda row: _value_for_window(row, "assessment_weight_due_by"), axis=1
    )
    work["vle_coverage_rate_window"] = work.apply(lambda row: _value_for_window(row, "vle_coverage_rate"), axis=1)
    work["vle_clicks_mean_window"] = work.apply(lambda row: _value_for_window(row, "vle_clicks_mean"), axis=1)
    work["vle_active_days_mean_window"] = work.apply(lambda row: _value_for_window(row, "vle_active_days_mean"), axis=1)
    return work


def _pearson(x: pd.Series, y: pd.Series) -> float:
    paired = pd.DataFrame({"x": x, "y": y}).dropna()
    if len(paired) < 3:
        return float("nan")
    if paired["x"].nunique() < 2 or paired["y"].nunique() < 2:
        return float("nan")
    return float(paired["x"].corr(paired["y"]))


def composition_association_rows(summary: pd.DataFrame, profiles: pd.DataFrame) -> pd.DataFrame:
    """Correlate allocation-boundary strength with module composition variables."""
    if summary.empty or profiles.empty:
        return pd.DataFrame()
    normalized = normalize_module_profiles(profiles)
    profile_cols = ["heldout_module", "window"] + [col for col in COMPOSITION_VARIABLES if col in normalized.columns]
    profile_part = normalized[profile_cols].drop_duplicates(["heldout_module", "window"])
    merged = summary.merge(profile_part, on=["heldout_module", "window"], how="left")

    rows: list[dict[str, Any]] = []
    for group_definition, part in merged.groupby("group_definition", dropna=False):
        for outcome in OUTCOME_METRICS:
            if outcome not in part.columns:
                continue
            for variable in COMPOSITION_VARIABLES:
                if variable not in part.columns:
                    continue
                r = _pearson(part[variable].astype(float), part[outcome].astype(float))
                rows.append(
                    {
                        "group_definition": group_definition,
                        "outcome_metric": outcome,
                        "mechanism_variable": variable,
                        "n_rows": int(part[[variable, outcome]].dropna().shape[0]),
                        "pearson_r": r,
                        "abs_pearson_r": abs(r) if pd.notna(r) else float("nan"),
                        "direction": "positive" if pd.notna(r) and r > 0 else "negative" if pd.notna(r) and r < 0 else "",
                    }
                )
    return pd.DataFrame(rows).sort_values(
        ["group_definition", "outcome_metric", "abs_pearson_r"],
        ascending=[True, True, False],
    ).reset_index(drop=True)


def module_window_strength_rows(summary: pd.DataFrame) -> pd.DataFrame:
    """Rate whether allocation boundaries persist across module/window/label settings."""
    if summary.empty:
        return pd.DataFrame(
            [
                {
                    "candidate_claim": "resource_share_module_window_stability",
                    "rating": "Reject",
                    "evidence": "summary_empty",
                    "next_action": "Generate module/window summaries before using this claim.",
                }
            ]
        )
    rows: list[dict[str, str]] = []
    for group_definition, part in summary.groupby("group_definition", dropna=False):
        n = len(part)
        benefit_stable = float(part["benefit_boundary_stable"].mean())
        non_size = float(part["non_size_signal_present"].mean())
        size_risk = float(part["size_artifact_risk"].mean())
        modules_with_benefit = int(part.loc[part["benefit_boundary_stable"], "heldout_module"].nunique())
        windows_with_benefit = int(part.loc[part["benefit_boundary_stable"], "window"].nunique())
        evidence = (
            f"module_windows={n}; benefit_stable_share={benefit_stable:.3f}; "
            f"non_size_share={non_size:.3f}; size_risk_share={size_risk:.3f}; "
            f"modules_with_benefit={modules_with_benefit}; windows_with_benefit={windows_with_benefit}"
        )
        benefit_rating = "Strong" if benefit_stable >= 0.75 and modules_with_benefit >= 5 else "Medium" if benefit_stable >= 0.50 else "Weak"
        non_size_rating = "Strong" if non_size >= 0.75 and size_risk < 0.50 else "Medium" if non_size >= 0.50 else "Weak"
        size_rating = "Strong" if size_risk >= 0.75 else "Medium" if size_risk >= 0.50 else "Weak"
        rows.extend(
            [
                {
                    "candidate_claim": f"benefit_allocation_module_window_stability_{group_definition}",
                    "rating": benefit_rating,
                    "evidence": evidence,
                    "next_action": "If Strong, inspect composition associations before upgrading the contribution.",
                },
                {
                    "candidate_claim": f"non_size_mechanism_module_window_stability_{group_definition}",
                    "rating": non_size_rating,
                    "evidence": evidence,
                    "next_action": "If Medium/Weak, keep group-size/composition as an alternative explanation.",
                },
                {
                    "candidate_claim": f"size_artifact_module_window_risk_{group_definition}",
                    "rating": size_rating,
                    "evidence": evidence,
                    "next_action": "If Strong/Medium, do not claim a clean non-size mechanism.",
                },
            ]
        )
    return pd.DataFrame(rows).sort_values("candidate_claim").reset_index(drop=True)


def top_composition_rows(associations: pd.DataFrame, top_n: int = 5) -> pd.DataFrame:
    if associations.empty:
        return pd.DataFrame()
    return (
        associations.sort_values(["group_definition", "outcome_metric", "abs_pearson_r"], ascending=[True, True, False])
        .groupby(["group_definition", "outcome_metric"], dropna=False)
        .head(top_n)
        .reset_index(drop=True)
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
    mechanism_rows_path: Path,
    profile_paths: list[str],
    summary_path: Path,
    associations_path: Path,
    top_associations_path: Path,
    strength_path: Path,
    strength: pd.DataFrame,
    top_associations: pd.DataFrame,
) -> str:
    strong = strength[strength["rating"] == "Strong"] if not strength.empty else pd.DataFrame()
    medium = strength[strength["rating"] == "Medium"] if not strength.empty else pd.DataFrame()
    lines = [
        "# EXP-12 Resource-Share Module/Composition Diagnostics",
        "",
        "## Purpose",
        "Test whether resource-share and benefit-allocation boundaries persist across module/window settings and whether module composition or early assessment timing explains them.",
        "",
        "## Inputs",
        f"- `{mechanism_rows_path.relative_to(ROOT)}`",
        *[f"- `{path}`" for path in profile_paths],
        "",
        "## Outputs",
        f"- `{summary_path.relative_to(ROOT)}`",
        f"- `{associations_path.relative_to(ROOT)}`",
        f"- `{top_associations_path.relative_to(ROOT)}`",
        f"- `{strength_path.relative_to(ROOT)}`",
        "",
        "## Interpretation Rule",
        "Strong benefit-allocation stability requires stable benefit boundaries across most module/window/label settings and at least five held-out modules. Non-size mechanism evidence remains downgraded if size-artifact risk is also high.",
        "",
        "## Strong Evidence",
    ]
    if strong.empty:
        lines.append("- No module/window claim reached Strong.")
    else:
        for _, row in strong.iterrows():
            lines.append(f"- `{row['candidate_claim']}` is Strong: {row['evidence']}.")
    if not medium.empty:
        lines.append("")
        lines.append("## Medium Evidence")
        for _, row in medium.iterrows():
            lines.append(f"- `{row['candidate_claim']}` is Medium: {row['evidence']}.")
    if not top_associations.empty:
        lines.append("")
        lines.append("## Top Composition Associations")
        for _, row in top_associations.head(12).iterrows():
            lines.append(
                f"- `{row['group_definition']}` `{row['outcome_metric']}` vs `{row['mechanism_variable']}`: "
                f"r={float(row['pearson_r']):.3f}, n={int(row['n_rows'])}."
            )
    lines.extend(
        [
            "",
            "## Next Step",
            "If benefit-allocation stability remains Strong but composition associations are also strong, run a stratified or adjusted diagnostic before treating the allocation boundary as a paper-level contribution.",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> None:
    args = parse_args()
    ensure_project_dirs(ROOT)
    tag = args.tag or datetime.now().strftime("%Y%m%d_%H%M%S")
    exp_id = f"exp_12_resource_share_module_composition_{tag}"

    mechanism_rows_path = ROOT / args.mechanism_rows
    mechanism_rows = pd.read_csv(mechanism_rows_path)
    profiles = _read_profiles(args.module_profiles)

    summary = module_window_summary_rows(mechanism_rows)
    associations = composition_association_rows(summary, profiles)
    top_associations = top_composition_rows(associations)
    strength = module_window_strength_rows(summary)

    table_dir = ROOT / "results" / "tables"
    summary_path = table_dir / f"{exp_id}_summary.csv"
    associations_path = table_dir / f"{exp_id}_composition_associations.csv"
    top_associations_path = table_dir / f"{exp_id}_top_composition_associations.csv"
    strength_path = table_dir / f"{exp_id}_strength.csv"
    write_csv(summary, summary_path)
    write_csv(associations, associations_path)
    write_csv(top_associations, top_associations_path)
    write_csv(strength, strength_path)

    report_path = ROOT / "docs" / "experiments" / "exp_12_resource_share_module_composition.md"
    report_path.write_text(
        _report_text(
            mechanism_rows_path=mechanism_rows_path,
            profile_paths=args.module_profiles,
            summary_path=summary_path,
            associations_path=associations_path,
            top_associations_path=top_associations_path,
            strength_path=strength_path,
            strength=strength,
            top_associations=top_associations,
        ),
        encoding="utf-8",
    )

    append_registry(
        ROOT / "docs" / "experiments" / "experiment_registry.md",
        exp_id,
        "resource-share diagnostics audit",
        "complete",
        "module/composition mechanism",
        [
            str(summary_path.relative_to(ROOT)),
            str(associations_path.relative_to(ROOT)),
            str(top_associations_path.relative_to(ROOT)),
            str(strength_path.relative_to(ROOT)),
            str(report_path.relative_to(ROOT)),
        ],
        "Tests whether resource-share and benefit-allocation boundaries persist across module/window settings and align with module composition or assessment timing.",
    )

    print(f"Wrote {summary_path.relative_to(ROOT)}")
    print(f"Wrote {associations_path.relative_to(ROOT)}")
    print(f"Wrote {top_associations_path.relative_to(ROOT)}")
    print(f"Wrote {strength_path.relative_to(ROOT)}")
    print(f"Wrote {report_path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
