#!/usr/bin/env python3
"""Analyze mechanisms behind weak module-level deployment diagnostics."""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data import ensure_project_dirs, write_csv
from src.registry import append_registry


DEFAULT_MECHANISM_VARIABLES = [
    "assessments_due_by_d30",
    "assessment_weight_due_by_d30",
    "ass_submitted_test_train_ratio",
    "vle_coverage_rate_d30",
    "vle_clicks_test_train_ratio",
    "vle_active_days_test_train_ratio",
    "test_prevalence",
    "unsuccessful_rate",
    "withdrawal_rate",
    "fail_only_rate",
    "prior_low_share",
    "prior_high_share",
    "lower_than_a_level_share",
    "a_level_share",
    "he_or_pg_share",
    "imd_missing_share",
]

DEFAULT_FAILURE_FLAGS = ["auc_fail", "support_gap_fail", "calibration_fail", "any_fail"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--diagnostics",
        default="results/tables/exp_10_module_heterogeneity_full_v1_diagnostics.csv",
        help="module-diagnostics audit module heterogeneity diagnostics CSV.",
    )
    parser.add_argument("--tag", default="full_v1")
    parser.add_argument("--window", type=int, default=30)
    parser.add_argument("--auc-threshold", type=float, default=0.75)
    parser.add_argument("--support-threshold", type=float, default=0.10)
    parser.add_argument("--calibration-threshold", type=float, default=0.05)
    return parser.parse_args()


def add_failure_flags(
    diagnostics: pd.DataFrame,
    *,
    auc_threshold: float = 0.75,
    support_threshold: float = 0.10,
    calibration_threshold: float = 0.05,
) -> pd.DataFrame:
    """Add threshold-failure indicators used for mechanism comparison."""
    out = diagnostics.copy()
    out["auc_fail"] = out["auc"] < auc_threshold
    out["support_gap_fail"] = out["support_recall_gap_k10"] < support_threshold
    out["calibration_fail"] = out["abs_calibration_gap"] > calibration_threshold
    out["any_fail"] = out[["auc_fail", "support_gap_fail", "calibration_fail"]].any(axis=1)
    return out


def _safe_mean(values: pd.Series) -> float:
    values = pd.to_numeric(values, errors="coerce").dropna()
    return float(values.mean()) if len(values) else float("nan")


def _safe_std(values: pd.Series) -> float:
    values = pd.to_numeric(values, errors="coerce").dropna()
    return float(values.std(ddof=0)) if len(values) else float("nan")


def _safe_corr(left: pd.Series, right: pd.Series) -> float:
    pair = pd.DataFrame({"left": pd.to_numeric(left, errors="coerce"), "right": pd.to_numeric(right, errors="coerce")}).dropna()
    if len(pair) < 3 or pair["left"].nunique() < 2 or pair["right"].nunique() < 2:
        return float("nan")
    return float(pair["left"].corr(pair["right"]))


def _standardized_difference(weak: pd.Series, nonweak: pd.Series, difference: float) -> float:
    weak_std = _safe_std(weak)
    nonweak_std = _safe_std(nonweak)
    if math.isnan(weak_std) or math.isnan(nonweak_std):
        return float("nan")
    pooled = math.sqrt((weak_std**2 + nonweak_std**2) / 2)
    if pooled == 0:
        return float("nan")
    return float(difference / pooled)


def _direction(difference: float, tolerance: float = 1e-12) -> str:
    if math.isnan(difference) or abs(difference) <= tolerance:
        return "similar"
    return "higher_in_weak" if difference > 0 else "lower_in_weak"


def _interpretation(variable: str, direction: str, failure_flag: str) -> str:
    if direction == "similar":
        return "no clear mean separation between weak and nonweak rows"
    if variable.startswith("assessments_due") or variable.startswith("assessment_weight"):
        if direction == "lower_in_weak":
            return f"{failure_flag} rows have fewer early assessment opportunities"
        return f"{failure_flag} rows have more early assessment exposure"
    if variable.startswith("ass_submitted") and direction == "lower_in_weak":
        return f"{failure_flag} rows have weaker assessment-submission signal relative to training modules"
    if variable.startswith("vle_clicks") or variable.startswith("vle_active"):
        return f"{failure_flag} rows show {direction.replace('_', ' ')} VLE activity shift"
    if variable == "test_prevalence" or variable.endswith("_rate"):
        return f"{failure_flag} rows differ in outcome base rate"
    if "prior" in variable or "a_level" in variable or "he_or_pg" in variable:
        return f"{failure_flag} rows differ in prior-education composition"
    if variable == "imd_missing_share":
        return f"{failure_flag} rows differ in IMD missingness"
    return f"{failure_flag} rows show {direction.replace('_', ' ')} {variable}"


def mechanism_summary_rows(
    diagnostics: pd.DataFrame,
    *,
    mechanism_variables: list[str] | None = None,
    failure_flags: list[str] | None = None,
) -> pd.DataFrame:
    """Compare candidate mechanism variables for weak vs nonweak diagnostic rows."""
    flagged = diagnostics.copy()
    if not set(DEFAULT_FAILURE_FLAGS).issubset(flagged.columns):
        flagged = add_failure_flags(flagged)

    variables = mechanism_variables or [col for col in DEFAULT_MECHANISM_VARIABLES if col in flagged.columns]
    flags = failure_flags or DEFAULT_FAILURE_FLAGS
    rows: list[dict[str, Any]] = []

    for failure_flag in flags:
        if failure_flag not in flagged.columns:
            continue
        weak_mask = flagged[failure_flag].fillna(False).astype(bool)
        for variable in variables:
            if variable not in flagged.columns:
                continue
            weak_values = pd.to_numeric(flagged.loc[weak_mask, variable], errors="coerce").dropna()
            nonweak_values = pd.to_numeric(flagged.loc[~weak_mask, variable], errors="coerce").dropna()
            weak_mean = _safe_mean(weak_values)
            nonweak_mean = _safe_mean(nonweak_values)
            difference = weak_mean - nonweak_mean if not (math.isnan(weak_mean) or math.isnan(nonweak_mean)) else float("nan")
            std_diff = _standardized_difference(weak_values, nonweak_values, difference)
            direction = _direction(difference)
            rows.append(
                {
                    "window": ",".join(str(int(v)) for v in sorted(flagged["window"].dropna().unique()))
                    if "window" in flagged
                    else "",
                    "failure_flag": failure_flag,
                    "mechanism_variable": variable,
                    "weak_n": int(len(weak_values)),
                    "nonweak_n": int(len(nonweak_values)),
                    "weak_mean": weak_mean,
                    "nonweak_mean": nonweak_mean,
                    "mean_difference": difference,
                    "abs_mean_difference": abs(difference) if not math.isnan(difference) else float("nan"),
                    "standardized_difference": std_diff,
                    "abs_standardized_difference": abs(std_diff) if not math.isnan(std_diff) else float("nan"),
                    "direction": direction,
                    "pearson_with_auc": _safe_corr(flagged[variable], flagged["auc"]) if "auc" in flagged else float("nan"),
                    "pearson_with_support_gap": _safe_corr(flagged[variable], flagged["support_recall_gap_k10"])
                    if "support_recall_gap_k10" in flagged
                    else float("nan"),
                    "pearson_with_abs_calibration_gap": _safe_corr(flagged[variable], flagged["abs_calibration_gap"])
                    if "abs_calibration_gap" in flagged
                    else float("nan"),
                    "interpretation": _interpretation(variable, direction, failure_flag),
                }
            )
    return pd.DataFrame(rows)


def module_flag_rows(diagnostics: pd.DataFrame) -> pd.DataFrame:
    """Return row-level flags and mechanism variables for auditability."""
    columns = [
        "window",
        "heldout_module",
        "feature_set",
        "auc",
        "support_recall_gap_k10",
        "abs_calibration_gap",
        "auc_fail",
        "support_gap_fail",
        "calibration_fail",
        "any_fail",
    ]
    columns.extend([col for col in DEFAULT_MECHANISM_VARIABLES if col in diagnostics.columns])
    return diagnostics[[col for col in columns if col in diagnostics.columns]].copy()


def top_mechanism_rows(summary: pd.DataFrame, top_n: int = 5) -> pd.DataFrame:
    """Select the largest standardized separations for each failure type."""
    if summary.empty:
        return summary.copy()
    ranked = summary.copy()
    ranked["_rank_value"] = ranked["abs_standardized_difference"].fillna(-1)
    ranked = ranked.sort_values(["failure_flag", "_rank_value", "abs_mean_difference"], ascending=[True, False, False])
    return ranked.groupby("failure_flag", as_index=False).head(top_n).drop(columns=["_rank_value"]).reset_index(drop=True)


def mechanism_strength_rows(summary: pd.DataFrame, flags: pd.DataFrame) -> pd.DataFrame:
    """Rate whether mechanism evidence is strong enough to explain the boundary."""
    if summary.empty:
        return pd.DataFrame(
            [
                {
                    "candidate_claim": "assessment_timing_shift_mechanism",
                    "rating": "Reject",
                    "evidence": "mechanism_summary_empty",
                    "next_action": "Regenerate mechanism diagnostics before using this claim.",
                }
            ]
        )

    cal_fail_count = int(flags["calibration_fail"].sum()) if "calibration_fail" in flags else 0
    all_count = int(len(flags))
    any_fail_count = int(flags["any_fail"].sum()) if "any_fail" in flags else 0

    def best_for(failure_flag: str, variables: list[str]) -> pd.Series | None:
        frame = summary[(summary["failure_flag"] == failure_flag) & (summary["mechanism_variable"].isin(variables))].copy()
        if frame.empty:
            return None
        frame["_rank_value"] = frame["abs_standardized_difference"].fillna(-1)
        return frame.sort_values(["_rank_value", "abs_mean_difference"], ascending=[False, False]).iloc[0]

    def strength_from(*best_rows: pd.Series | None) -> str:
        values = [
            float(row["abs_standardized_difference"])
            for row in best_rows
            if row is not None and pd.notna(row["abs_standardized_difference"])
        ]
        best = max(values) if values else float("nan")
        if pd.notna(best) and best >= 1.0:
            return "Strong"
        if pd.notna(best) and best >= 0.5:
            return "Medium"
        return "Weak"

    def fmt_best(label: str, row: pd.Series | None) -> str:
        if row is None:
            return f"{label}=none"
        std = row["standardized_difference"]
        std_text = f"{std:.3f}" if pd.notna(std) else "nan"
        return (
            f"{label}={row['mechanism_variable']}; direction={row['direction']}; "
            f"std_diff={std_text}; weak_n={int(row['weak_n'])}; nonweak_n={int(row['nonweak_n'])}"
        )

    due_variables = ["assessments_due_by_d30", "assessment_weight_due_by_d30"]
    assessment_variables = ["ass_submitted_test_train_ratio", *due_variables]
    composition_variables = [
        "prior_low_share",
        "prior_high_share",
        "lower_than_a_level_share",
        "a_level_share",
        "he_or_pg_share",
    ]
    vle_variables = ["vle_coverage_rate_d30", "vle_clicks_test_train_ratio", "vle_active_days_test_train_ratio"]
    base_rate_variables = ["test_prevalence", "unsuccessful_rate", "withdrawal_rate", "fail_only_rate"]

    auc_due = best_for("auc_fail", due_variables)
    auc_assessment = best_for("auc_fail", assessment_variables)
    support_composition = best_for("support_gap_fail", composition_variables)
    support_assessment = best_for("support_gap_fail", assessment_variables)
    support_vle = best_for("support_gap_fail", vle_variables)
    calibration_base_rate = best_for("calibration_fail", base_rate_variables)
    calibration_composition = best_for("calibration_fail", composition_variables)

    rows: list[dict[str, str]] = [
        {
            "candidate_claim": "auc_failure_missing_early_assessment",
            "rating": strength_from(auc_due, auc_assessment),
            "evidence": f"{fmt_best('due_best', auc_due)}; {fmt_best('assessment_signal_best', auc_assessment)}",
            "next_action": "Test calibration or delayed-assessment handling for modules without early assessments; do not generalize to all weak rows.",
        },
        {
            "candidate_claim": "support_gap_prior_education_or_assessment_signal",
            "rating": strength_from(support_composition, support_assessment),
            "evidence": f"{fmt_best('composition_best', support_composition)}; {fmt_best('assessment_best', support_assessment)}",
            "next_action": "Treat support-list inequality as composition- and signal-dependent; test policy allocation or subgroup calibration next.",
        },
        {
            "candidate_claim": "vle_activity_shift_mechanism",
            "rating": strength_from(support_vle),
            "evidence": fmt_best("vle_best", support_vle),
            "next_action": "Keep as secondary unless later splits show stronger VLE-shift separation.",
        },
        {
            "candidate_claim": "calibration_base_rate_or_composition_boundary",
            "rating": strength_from(calibration_base_rate, calibration_composition),
            "evidence": f"{fmt_best('base_rate_best', calibration_base_rate)}; {fmt_best('composition_best', calibration_composition)}",
            "next_action": "Run module-level or subgroup calibration tests before using calibration as a central mechanism.",
        },
        {
            "candidate_claim": "calibration_drift_boundary",
            "rating": "Strong" if all_count and cal_fail_count / all_count >= 0.75 else "Medium" if cal_fail_count else "Weak",
            "evidence": f"calibration_fail={cal_fail_count}/{all_count}; any_fail={any_fail_count}/{all_count}",
            "next_action": "Run subgroup or module-level calibration/post-processing tests if calibration remains central.",
        },
    ]
    return pd.DataFrame(rows)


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

    diagnostics_path = ROOT / args.diagnostics
    diagnostics = pd.read_csv(diagnostics_path)
    focus = diagnostics[diagnostics["window"] == args.window].copy()
    flags = add_failure_flags(
        focus,
        auc_threshold=args.auc_threshold,
        support_threshold=args.support_threshold,
        calibration_threshold=args.calibration_threshold,
    )
    summary = mechanism_summary_rows(flags)
    top = top_mechanism_rows(summary)
    strength = mechanism_strength_rows(summary, flags)

    exp_id = f"exp_10_module_shift_mechanisms_{args.tag}_d{args.window}"
    flags_path = ROOT / "results" / "tables" / f"{exp_id}_module_flags.csv"
    summary_path = ROOT / "results" / "tables" / f"{exp_id}_feature_summary.csv"
    top_path = ROOT / "results" / "tables" / f"{exp_id}_top_mechanisms.csv"
    strength_path = ROOT / "results" / "tables" / f"{exp_id}_strength.csv"
    report_path = ROOT / "docs" / "experiments" / "exp_10_module_shift_mechanisms.md"
    strength_md_path = ROOT / "docs" / "evidence" / "experimental_strength_matrix.md"

    write_csv(module_flag_rows(flags), flags_path)
    write_csv(summary, summary_path)
    write_csv(top, top_path)
    write_csv(strength, strength_path)

    report_path.write_text(
        "\n".join(
            [
                "# EXP-10 Module Shift Mechanism Diagnostics",
                "",
                "## Purpose",
                "Test whether assessment timing, VLE activity shift, base-rate shift, calibration drift, or prior-education composition explains weak leave-one-module-out day-30 deployment rows.",
                "",
                "## Configuration",
                f"- Source diagnostics: `{diagnostics_path.relative_to(ROOT)}`",
                f"- Window: day `{args.window}`",
                f"- AUC failure threshold: `< {args.auc_threshold}`",
                f"- Support-gap failure threshold: `< {args.support_threshold}`",
                f"- Calibration failure threshold: `> {args.calibration_threshold}`",
                "",
                "## Outputs",
                f"- `{flags_path.relative_to(ROOT)}`",
                f"- `{summary_path.relative_to(ROOT)}`",
                f"- `{top_path.relative_to(ROOT)}`",
                f"- `{strength_path.relative_to(ROOT)}`",
                "",
                "## Mechanism Strength",
                markdown_table(strength),
                "",
                "## Top Mechanism Separations",
                markdown_table(top, max_rows=20),
                "",
                "## Interpretation",
                "- This diagnostic supports deployment-boundary explanation, not causal claims.",
                "- Mechanism variables are module-level associations; they identify what to test next, not why students succeed or fail.",
                "- Strong mechanism evidence here can justify targeted calibration or policy-simulation follow-up, but not formal reporting by itself.",
                "",
            ]
        ),
        encoding="utf-8",
    )

    existing_strength = strength_md_path.read_text(encoding="utf-8") if strength_md_path.exists() else "# Experimental Strength Matrix\n"
    if "## Latest module-diagnostics audit Mechanism Diagnostic" in existing_strength:
        existing_strength = existing_strength.split("## Latest module-diagnostics audit Mechanism Diagnostic")[0].rstrip() + "\n"
    strength_md_path.write_text(
        existing_strength
        + "\n## Latest module-diagnostics audit Mechanism Diagnostic\n"
        + markdown_table(strength)
        + "\n\n## Mechanism Decision\n"
        + "Use these results to decide whether the next contribution line should become deployment-boundary fairness. "
        + "Do not use them to claim module-invariant intervention fairness.\n",
        encoding="utf-8",
    )

    append_registry(
        ROOT / "docs" / "experiments" / "experiment_registry.md",
        exp_id,
        "module-diagnostics audit",
        "complete",
        "mechanism boundary",
        [
            str(flags_path.relative_to(ROOT)),
            str(summary_path.relative_to(ROOT)),
            str(top_path.relative_to(ROOT)),
            str(strength_path.relative_to(ROOT)),
            str(report_path.relative_to(ROOT)),
            str(strength_md_path.relative_to(ROOT)),
        ],
        "Day-30 module shift mechanism diagnostics compare weak and nonweak deployment rows before any further formal reporting.",
    )

    print(f"Wrote {flags_path.relative_to(ROOT)}")
    print(f"Wrote {summary_path.relative_to(ROOT)}")
    print(f"Wrote {top_path.relative_to(ROOT)}")
    print(f"Wrote {strength_path.relative_to(ROOT)}")
    print(f"Wrote {report_path.relative_to(ROOT)}")
    print(f"Wrote {strength_md_path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
