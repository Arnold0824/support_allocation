#!/usr/bin/env python3
"""Summarize feature-set and policy-repair gates for allocation boundaries."""

from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path
import sys
from typing import Any

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data import ensure_project_dirs, write_csv
from src.registry import append_registry


SETTING_KEYS = ["label", "window", "heldout_module", "feature_set", "model", "group_column", "k"]
MODEL_KEYS = ["label", "window", "heldout_module", "feature_set", "model", "group_column"]
DELTA_KEYS = ["label", "window", "heldout_module", "model", "group_column", "k"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--topk",
        default="results/tables/exp_11_metric_mismatch_stress_test_resource_feature_sets_safe_education_v1_topk.csv",
    )
    parser.add_argument(
        "--overall",
        default="results/tables/exp_11_metric_mismatch_stress_test_resource_feature_sets_safe_education_v1_overall.csv",
    )
    parser.add_argument(
        "--policy-deltas",
        default="results/tables/exp_10_policy_allocation_full_v1_d30_deltas.csv",
    )
    parser.add_argument("--tag", default=None)
    return parser.parse_args()


def _gap(values: pd.Series) -> float:
    clean = values.dropna().astype(float)
    if clean.empty:
        return float("nan")
    return float(clean.max() - clean.min())


def _gap_column(frame: pd.DataFrame, column: str) -> float:
    if column not in frame.columns:
        return float("nan")
    return _gap(frame[column])


def allocation_feature_gap_rows(topk: pd.DataFrame, overall: pd.DataFrame) -> pd.DataFrame:
    """Collapse group-level top-k rows into one allocation-gap row per setting."""
    if topk.empty:
        return pd.DataFrame()

    overall_model_keys = [col for col in MODEL_KEYS if col in overall.columns]
    overall_cols = overall_model_keys + [col for col in ["auc", "abs_calibration_gap"] if col in overall.columns]
    overall_part = overall[overall_cols].drop_duplicates(overall_model_keys) if overall_model_keys else pd.DataFrame()
    rows: list[dict[str, Any]] = []
    keys = [key for key in SETTING_KEYS if key in topk.columns]
    for values, part in topk.groupby(keys, dropna=False):
        if len(part) < 2:
            continue
        values_tuple = values if isinstance(values, tuple) else (values,)
        row = dict(zip(keys, values_tuple))
        total_benefit = float(part["benefit_count"].astype(float).sum()) if "benefit_count" in part.columns else 0.0
        if total_benefit > 0:
            benefit_share = part["benefit_count"].astype(float) / total_benefit
            benefit_share_gap = _gap(benefit_share)
        else:
            benefit_share_gap = float("nan")
        row.update(
            {
                "n_groups": int(len(part)),
                "selected_n": float(part["selected_n"].astype(float).iloc[0]) if "selected_n" in part.columns else float("nan"),
                "resource_share_gap": _gap_column(part, "resource_share"),
                "benefit_share_gap": benefit_share_gap,
                "support_recall_gap": _gap_column(part, "support_recall"),
                "false_alarm_burden_gap": _gap_column(part, "false_alarm_burden"),
                "selected_rate_gap": _gap_column(part, "selected_rate"),
                "resource_gap_high": bool(_gap_column(part, "resource_share") >= 0.10),
                "benefit_gap_high": bool(pd.notna(benefit_share_gap) and benefit_share_gap >= 0.10),
                "support_gap_high": bool(_gap_column(part, "support_recall") >= 0.10),
            }
        )
        rows.append(row)

    gap_rows = pd.DataFrame(rows)
    if gap_rows.empty or overall_part.empty:
        gap_rows["auc"] = float("nan")
        gap_rows["abs_calibration_gap"] = float("nan")
        gap_rows["auc_usable"] = False
        return gap_rows
    merge_keys = [col for col in MODEL_KEYS if col in gap_rows.columns and col in overall_part.columns]
    merged = gap_rows.merge(overall_part, on=merge_keys, how="left") if merge_keys else gap_rows.copy()
    merged["auc_usable"] = merged["auc"].astype(float) >= 0.75
    return merged.sort_values(keys).reset_index(drop=True)


def _mean_bool(values: pd.Series) -> float:
    if values.empty:
        return float("nan")
    return float(values.astype(bool).mean())


def feature_set_summary_rows(gap_rows: pd.DataFrame) -> pd.DataFrame:
    """Summarize allocation-gap persistence by feature set."""
    if gap_rows.empty:
        return pd.DataFrame()
    rows: list[dict[str, Any]] = []
    for feature_set, part in gap_rows.groupby("feature_set", dropna=False):
        model_part = part.drop_duplicates([col for col in MODEL_KEYS if col in part.columns])
        rows.append(
            {
                "feature_set": feature_set,
                "n_topk_settings": int(len(part)),
                "n_model_settings": int(len(model_part)),
                "auc_usable_model_share": _mean_bool(model_part["auc_usable"]),
                "mean_auc": float(model_part["auc"].mean()),
                "min_auc": float(model_part["auc"].min()),
                "mean_resource_share_gap": float(part["resource_share_gap"].mean()),
                "mean_benefit_share_gap": float(part["benefit_share_gap"].mean()),
                "mean_support_recall_gap": float(part["support_recall_gap"].mean()),
                "resource_high_share": _mean_bool(part["resource_gap_high"]),
                "benefit_high_share": _mean_bool(part["benefit_gap_high"]),
                "support_high_share": _mean_bool(part["support_gap_high"]),
            }
        )
    return pd.DataFrame(rows).sort_values("feature_set").reset_index(drop=True)


def feature_set_delta_rows(gap_rows: pd.DataFrame, baseline_feature_set: str = "full") -> pd.DataFrame:
    """Compare each non-baseline feature set to full for matched top-k settings."""
    if gap_rows.empty:
        return pd.DataFrame()
    baseline = gap_rows[gap_rows["feature_set"] == baseline_feature_set].copy()
    if baseline.empty:
        return pd.DataFrame()
    keep_cols = DELTA_KEYS + [
        "resource_share_gap",
        "benefit_share_gap",
        "support_recall_gap",
        "false_alarm_burden_gap",
        "selected_rate_gap",
        "auc",
    ]
    baseline = baseline[[col for col in keep_cols if col in baseline.columns]].rename(
        columns={
            "resource_share_gap": "baseline_resource_share_gap",
            "benefit_share_gap": "baseline_benefit_share_gap",
            "support_recall_gap": "baseline_support_recall_gap",
            "false_alarm_burden_gap": "baseline_false_alarm_burden_gap",
            "selected_rate_gap": "baseline_selected_rate_gap",
            "auc": "baseline_auc",
        }
    )
    rows = gap_rows[gap_rows["feature_set"] != baseline_feature_set].merge(
        baseline,
        on=[col for col in DELTA_KEYS if col in gap_rows.columns],
        how="inner",
    )
    if rows.empty:
        return rows
    for metric in [
        "resource_share_gap",
        "benefit_share_gap",
        "support_recall_gap",
        "false_alarm_burden_gap",
        "selected_rate_gap",
    ]:
        rows[f"{metric}_delta_from_full"] = rows[metric] - rows[f"baseline_{metric}"]
    rows["auc_delta_from_full"] = rows["auc"] - rows["baseline_auc"]
    rows["resource_gap_reduced_ge_05"] = rows["resource_share_gap_delta_from_full"] <= -0.05
    rows["benefit_gap_reduced_ge_05"] = rows["benefit_share_gap_delta_from_full"] <= -0.05
    rows["resource_and_benefit_reduced_ge_05"] = rows["resource_gap_reduced_ge_05"] & rows["benefit_gap_reduced_ge_05"]
    rows["resource_and_benefit_still_high"] = (rows["resource_share_gap"] >= 0.10) & (rows["benefit_share_gap"] >= 0.10)
    return rows.sort_values(["feature_set"] + [col for col in DELTA_KEYS if col in rows.columns]).reset_index(drop=True)


def feature_delta_summary_rows(deltas: pd.DataFrame) -> pd.DataFrame:
    if deltas.empty:
        return pd.DataFrame()
    rows: list[dict[str, Any]] = []
    for feature_set, part in deltas.groupby("feature_set", dropna=False):
        rows.append(
            {
                "feature_set": feature_set,
                "n_matched_settings": int(len(part)),
                "mean_resource_delta_from_full": float(part["resource_share_gap_delta_from_full"].mean()),
                "mean_benefit_delta_from_full": float(part["benefit_share_gap_delta_from_full"].mean()),
                "mean_support_delta_from_full": float(part["support_recall_gap_delta_from_full"].mean()),
                "mean_auc_delta_from_full": float(part["auc_delta_from_full"].mean()),
                "resource_reduced_share": _mean_bool(part["resource_gap_reduced_ge_05"]),
                "benefit_reduced_share": _mean_bool(part["benefit_gap_reduced_ge_05"]),
                "both_reduced_share": _mean_bool(part["resource_and_benefit_reduced_ge_05"]),
                "still_high_share": _mean_bool(part["resource_and_benefit_still_high"]),
            }
        )
    return pd.DataFrame(rows).sort_values("feature_set").reset_index(drop=True)


def policy_repair_summary_rows(deltas: pd.DataFrame) -> pd.DataFrame:
    """Summarize whether simple policies repair resource gaps without major tradeoffs."""
    if deltas.empty:
        return pd.DataFrame()
    work = deltas.copy()
    work["resource_gap_improved_flag"] = work["resource_share_gap_delta"] <= -0.10
    work["support_gap_improved_flag"] = work["support_recall_gap_delta"] <= -0.05
    work["support_tradeoff_flag"] = work["total_support_recall_delta"] < -0.02
    work["false_alarm_tradeoff_flag"] = work["false_alarm_burden_gap_delta"] > 0.02
    work["any_tradeoff_flag"] = work["support_tradeoff_flag"] | work["false_alarm_tradeoff_flag"]
    work["clean_resource_gap_improved_flag"] = work["resource_gap_improved_flag"] & ~work["any_tradeoff_flag"]
    rows: list[dict[str, Any]] = []
    for policy, part in work.groupby("policy", dropna=False):
        rows.append(
            {
                "policy": policy,
                "n_policy_settings": int(len(part)),
                "resource_gap_improved": int(part["resource_gap_improved_flag"].sum()),
                "clean_resource_gap_improved": int(part["clean_resource_gap_improved_flag"].sum()),
                "support_gap_improved": int(part["support_gap_improved_flag"].sum()),
                "support_tradeoff_rows": int(part["support_tradeoff_flag"].sum()),
                "false_alarm_tradeoff_rows": int(part["false_alarm_tradeoff_flag"].sum()),
                "mean_resource_share_gap_delta": float(part["resource_share_gap_delta"].mean()),
                "mean_support_recall_gap_delta": float(part["support_recall_gap_delta"].mean()),
                "mean_total_support_recall_delta": float(part["total_support_recall_delta"].mean()),
                "mean_false_alarm_burden_gap_delta": float(part["false_alarm_burden_gap_delta"].mean()),
                "clean_resource_improvement_share": float(part["clean_resource_gap_improved_flag"].mean()),
            }
        )
    return pd.DataFrame(rows).sort_values("policy").reset_index(drop=True)


def _rating_from_shares(resource_share: float, benefit_share: float, auc_share: float) -> str:
    if resource_share >= 0.75 and benefit_share >= 0.75 and auc_share >= 0.75:
        return "Strong"
    if resource_share >= 0.75 and benefit_share >= 0.75:
        return "Medium"
    if resource_share >= 0.50 or benefit_share >= 0.50:
        return "Weak"
    return "Reject"


def strength_rows(
    feature_summary: pd.DataFrame,
    delta_summary: pd.DataFrame,
    policy_summary: pd.DataFrame,
) -> pd.DataFrame:
    rows: list[dict[str, str]] = []
    if feature_summary.empty:
        rows.append(
            {
                "candidate_claim": "allocation_boundary_feature_set_persistence",
                "rating": "Reject",
                "evidence": "feature_summary_empty",
                "next_action": "Generate feature-set top-k allocation summaries.",
            }
        )
    else:
        for _, row in feature_summary.iterrows():
            feature_set = str(row["feature_set"])
            resource_share = float(row["resource_high_share"])
            benefit_share = float(row["benefit_high_share"])
            auc_share = float(row["auc_usable_model_share"])
            evidence = (
                f"n_topk={int(row['n_topk_settings'])}; n_model={int(row['n_model_settings'])}; "
                f"resource_high_share={resource_share:.3f}; benefit_high_share={benefit_share:.3f}; "
                f"auc_usable_model_share={auc_share:.3f}; mean_resource_gap={float(row['mean_resource_share_gap']):.3f}; "
                f"mean_benefit_gap={float(row['mean_benefit_share_gap']):.3f}"
            )
            rows.append(
                {
                    "candidate_claim": f"allocation_boundary_persists_{feature_set}",
                    "rating": _rating_from_shares(resource_share, benefit_share, auc_share),
                    "evidence": evidence,
                    "next_action": "If Strong/Medium, inspect deltas from full before claiming feature-set robustness.",
                }
            )

    if not delta_summary.empty:
        indexed = delta_summary.set_index("feature_set")
        for feature_set, claim_name in [
            ("sensitive_removed", "fairness_through_unawareness_does_not_remove_allocation_boundary"),
            ("proxy_controlled", "proxy_control_does_not_remove_allocation_boundary"),
            ("behavior_only", "behavior_only_retains_allocation_boundary"),
        ]:
            if feature_set not in indexed.index:
                continue
            row = indexed.loc[feature_set]
            still_high = float(row["still_high_share"])
            both_reduced = float(row["both_reduced_share"])
            mean_auc_delta = float(row["mean_auc_delta_from_full"])
            if still_high >= 0.75 and both_reduced < 0.25 and mean_auc_delta >= -0.10:
                rating = "Strong"
            elif still_high >= 0.75:
                rating = "Medium"
            elif still_high >= 0.50:
                rating = "Weak"
            else:
                rating = "Reject"
            evidence = (
                f"matched={int(row['n_matched_settings'])}; still_high_share={still_high:.3f}; "
                f"both_reduced_share={both_reduced:.3f}; mean_resource_delta={float(row['mean_resource_delta_from_full']):.3f}; "
                f"mean_benefit_delta={float(row['mean_benefit_delta_from_full']):.3f}; mean_auc_delta={mean_auc_delta:.3f}"
            )
            rows.append(
                {
                    "candidate_claim": claim_name,
                    "rating": rating,
                    "evidence": evidence,
                    "next_action": "Use as feature-set gate evidence; do not infer causality from feature removal.",
                }
            )

    if policy_summary.empty:
        rows.append(
            {
                "candidate_claim": "simple_policy_repairs_resource_allocation_boundary",
                "rating": "Reject",
                "evidence": "policy_summary_empty",
                "next_action": "Run policy allocation stress test before making repair claims.",
            }
        )
    else:
        total_settings = int(policy_summary["n_policy_settings"].sum())
        clean_improvements = int(policy_summary["clean_resource_gap_improved"].sum())
        support_tradeoffs = int(policy_summary["support_tradeoff_rows"].sum())
        false_alarm_tradeoffs = int(policy_summary["false_alarm_tradeoff_rows"].sum())
        clean_share = clean_improvements / total_settings if total_settings else 0.0
        tradeoff_share = (support_tradeoffs + false_alarm_tradeoffs) / total_settings if total_settings else 0.0
        repair_rating = "Strong" if clean_share >= 0.50 else "Medium" if clean_share >= 0.25 else "Weak"
        tradeoff_rating = "Strong" if tradeoff_share >= 0.33 else "Medium" if tradeoff_share > 0 else "Weak"
        evidence = (
            f"clean_resource_gap_improved={clean_improvements}/{total_settings}; "
            f"support_tradeoffs={support_tradeoffs}; false_alarm_tradeoffs={false_alarm_tradeoffs}"
        )
        rows.extend(
            [
                {
                    "candidate_claim": "simple_policy_repairs_resource_allocation_boundary",
                    "rating": repair_rating,
                    "evidence": evidence,
                    "next_action": "Only Strong/Medium with low tradeoff can support a practical repair claim.",
                },
                {
                    "candidate_claim": "simple_policy_repair_tradeoff_boundary",
                    "rating": tradeoff_rating,
                    "evidence": evidence,
                    "next_action": "If Medium/Strong, frame policy simulation as tradeoff evidence rather than a clean fix.",
                },
            ]
        )
    return pd.DataFrame(rows).sort_values("candidate_claim").reset_index(drop=True)


def _markdown_table(df: pd.DataFrame) -> str:
    if df.empty:
        return "_No rows._"
    columns = list(df.columns)
    lines = [
        "| " + " | ".join(columns) + " |",
        "| " + " | ".join(["---"] * len(columns)) + " |",
    ]
    for _, row in df.iterrows():
        values = []
        for col in columns:
            value = row[col]
            if isinstance(value, float):
                value = f"{value:.3f}" if pd.notna(value) else ""
            values.append(str(value).replace("|", "/"))
        lines.append("| " + " | ".join(values) + " |")
    return "\n".join(lines)


def _report_text(
    *,
    topk_path: Path,
    overall_path: Path,
    policy_deltas_path: Path,
    gap_path: Path,
    feature_summary_path: Path,
    delta_summary_path: Path,
    policy_summary_path: Path,
    strength_path: Path,
    strength: pd.DataFrame,
    feature_summary: pd.DataFrame,
    delta_summary: pd.DataFrame,
    policy_summary: pd.DataFrame,
) -> str:
    lines = [
        "# EXP-13 Resource Feature/Policy Gate",
        "",
        "## Purpose",
        "Test whether the resource/benefit allocation boundary survives feature-set removal and whether simple allocation policies repair it without unacceptable support or burden tradeoffs.",
        "",
        "## Inputs",
        f"- `{topk_path.relative_to(ROOT)}`",
        f"- `{overall_path.relative_to(ROOT)}`",
        f"- `{policy_deltas_path.relative_to(ROOT)}`",
        "",
        "## Outputs",
        f"- `{gap_path.relative_to(ROOT)}`",
        f"- `{feature_summary_path.relative_to(ROOT)}`",
        f"- `{delta_summary_path.relative_to(ROOT)}`",
        f"- `{policy_summary_path.relative_to(ROOT)}`",
        f"- `{strength_path.relative_to(ROOT)}`",
        "",
        "## Strength",
        _markdown_table(strength),
        "",
        "## Feature-Set Summary",
        _markdown_table(feature_summary),
        "",
        "## Feature Deltas From Full",
        _markdown_table(delta_summary),
        "",
        "## Policy Repair Summary",
        _markdown_table(policy_summary),
        "",
        "## Interpretation Rule",
        "- Feature removal is not causal proof. It is a stress test of whether allocation consequences depend on sensitive/proxy feature blocks.",
        "- A policy is not a repair if it reduces resource-share gaps while lowering total support recall or worsening false-alarm burden gaps.",
        "- If behavior-only retains allocation gaps but predictive usability weakens, treat it as mechanism/boundary evidence rather than a deployable model claim.",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    args = parse_args()
    ensure_project_dirs(ROOT)
    tag = args.tag or datetime.now().strftime("%Y%m%d_%H%M%S")
    exp_id = f"exp_13_resource_feature_policy_gate_{tag}"

    topk_path = ROOT / args.topk
    overall_path = ROOT / args.overall
    policy_deltas_path = ROOT / args.policy_deltas
    topk = pd.read_csv(topk_path)
    overall = pd.read_csv(overall_path)
    policy_deltas = pd.read_csv(policy_deltas_path) if policy_deltas_path.exists() else pd.DataFrame()

    gap_rows = allocation_feature_gap_rows(topk, overall)
    feature_summary = feature_set_summary_rows(gap_rows)
    feature_deltas = feature_set_delta_rows(gap_rows)
    delta_summary = feature_delta_summary_rows(feature_deltas)
    policy_summary = policy_repair_summary_rows(policy_deltas)
    strength = strength_rows(feature_summary, delta_summary, policy_summary)

    table_dir = ROOT / "results" / "tables"
    gap_path = table_dir / f"{exp_id}_gap_rows.csv"
    feature_summary_path = table_dir / f"{exp_id}_feature_summary.csv"
    feature_deltas_path = table_dir / f"{exp_id}_feature_deltas.csv"
    delta_summary_path = table_dir / f"{exp_id}_feature_delta_summary.csv"
    policy_summary_path = table_dir / f"{exp_id}_policy_repair_summary.csv"
    strength_path = table_dir / f"{exp_id}_strength.csv"
    write_csv(gap_rows, gap_path)
    write_csv(feature_summary, feature_summary_path)
    write_csv(feature_deltas, feature_deltas_path)
    write_csv(delta_summary, delta_summary_path)
    write_csv(policy_summary, policy_summary_path)
    write_csv(strength, strength_path)

    report_path = ROOT / "docs" / "experiments" / "exp_13_resource_feature_policy_gate.md"
    report_path.write_text(
        _report_text(
            topk_path=topk_path,
            overall_path=overall_path,
            policy_deltas_path=policy_deltas_path,
            gap_path=gap_path,
            feature_summary_path=feature_summary_path,
            delta_summary_path=delta_summary_path,
            policy_summary_path=policy_summary_path,
            strength_path=strength_path,
            strength=strength,
            feature_summary=feature_summary,
            delta_summary=delta_summary,
            policy_summary=policy_summary,
        ),
        encoding="utf-8",
    )

    append_registry(
        ROOT / "docs" / "experiments" / "experiment_registry.md",
        exp_id,
        "feature and policy diagnostics audit",
        "complete",
        "feature/policy allocation gate",
        [
            str(gap_path.relative_to(ROOT)),
            str(feature_summary_path.relative_to(ROOT)),
            str(delta_summary_path.relative_to(ROOT)),
            str(policy_summary_path.relative_to(ROOT)),
            str(strength_path.relative_to(ROOT)),
            str(report_path.relative_to(ROOT)),
        ],
        "Tests whether feature removal or simple allocation policies eliminate resource/benefit allocation boundaries without tradeoffs.",
    )

    print(f"Wrote {gap_path.relative_to(ROOT)}")
    print(f"Wrote {feature_summary_path.relative_to(ROOT)}")
    print(f"Wrote {feature_deltas_path.relative_to(ROOT)}")
    print(f"Wrote {delta_summary_path.relative_to(ROOT)}")
    print(f"Wrote {policy_summary_path.relative_to(ROOT)}")
    print(f"Wrote {strength_path.relative_to(ROOT)}")
    print(f"Wrote {report_path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
