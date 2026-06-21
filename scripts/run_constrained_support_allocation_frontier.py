#!/usr/bin/env python3
"""Build a constrained support-allocation frontier for constrained allocation frontier."""

from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path
import sys
from typing import Any, Iterable

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data import ensure_project_dirs, write_csv
from src.registry import append_registry
from scripts.run_policy_allocation_stress_test import markdown_table


SETTING_COLUMNS = [
    "window",
    "heldout_module",
    "label",
    "model",
    "feature_set",
    "evaluation_group_column",
    "policy_group_column",
    "k",
]
POLICY_BASELINE = "group_blind_topk"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--results",
        default="results/tables/exp_14_allocation_method_gate_v1_results.csv",
        help="Policy-level allocation results with group_blind_topk and policy rows.",
    )
    parser.add_argument("--resource-gap-caps", nargs="+", type=float, default=[0.10, 0.15, 0.20, 0.25])
    parser.add_argument("--support-recall-loss-caps", nargs="+", type=float, default=[0.00, 0.02, 0.05])
    parser.add_argument("--false-alarm-gap-increase-caps", nargs="+", type=float, default=[0.00, 0.03, 0.05])
    parser.add_argument("--tag", default=None)
    return parser.parse_args()


def _setting_columns(results: pd.DataFrame) -> list[str]:
    return [col for col in SETTING_COLUMNS if col in results.columns]


def _safe_float(value: Any, default: float = float("nan")) -> float:
    if pd.isna(value):
        return default
    return float(value)


def frontier_rows(
    results: pd.DataFrame,
    *,
    resource_gap_caps: Iterable[float],
    support_recall_loss_caps: Iterable[float],
    false_alarm_gap_increase_caps: Iterable[float],
) -> pd.DataFrame:
    """Evaluate policy rows against explicit resource, support, and burden constraints."""
    if results.empty:
        return pd.DataFrame()
    setting_cols = _setting_columns(results)
    rows: list[dict[str, Any]] = []
    for keys, part in results.groupby(setting_cols, dropna=False):
        if not isinstance(keys, tuple):
            keys = (keys,)
        key_map = dict(zip(setting_cols, keys))
        baseline_rows = part[part["policy"] == POLICY_BASELINE]
        if baseline_rows.empty:
            continue
        baseline = baseline_rows.iloc[0]
        baseline_selected_n = _safe_float(baseline.get("selected_n"))
        baseline_total_support = _safe_float(baseline.get("total_support_recall"))
        baseline_false_alarm_gap = _safe_float(baseline.get("false_alarm_burden_gap"))
        baseline_resource_gap = _safe_float(baseline.get("resource_share_gap"))
        for _, row in part[part["policy"] != POLICY_BASELINE].iterrows():
            policy_selected_n = _safe_float(row.get("selected_n"))
            resource_gap = _safe_float(row.get("resource_share_gap"))
            total_support = _safe_float(row.get("total_support_recall"))
            false_alarm_gap = _safe_float(row.get("false_alarm_burden_gap"))
            support_loss = baseline_total_support - total_support
            false_alarm_increase = false_alarm_gap - baseline_false_alarm_gap
            resource_gap_delta = resource_gap - baseline_resource_gap
            selected_capacity_ok = policy_selected_n <= baseline_selected_n
            resource_gap_reduced = resource_gap_delta < 0
            for resource_cap in resource_gap_caps:
                for support_cap in support_recall_loss_caps:
                    for false_alarm_cap in false_alarm_gap_increase_caps:
                        resource_cap_ok = resource_gap <= float(resource_cap)
                        support_loss_ok = support_loss <= float(support_cap)
                        false_alarm_ok = false_alarm_increase <= float(false_alarm_cap)
                        passes = bool(selected_capacity_ok and resource_cap_ok and support_loss_ok and false_alarm_ok)
                        rows.append(
                            {
                                **key_map,
                                "policy": row["policy"],
                                "baseline_selected_n": baseline_selected_n,
                                "policy_selected_n": policy_selected_n,
                                "selected_capacity_ok": bool(selected_capacity_ok),
                                "resource_gap_cap": float(resource_cap),
                                "support_recall_loss_cap": float(support_cap),
                                "false_alarm_gap_increase_cap": float(false_alarm_cap),
                                "resource_share_gap": resource_gap,
                                "baseline_resource_share_gap": baseline_resource_gap,
                                "resource_share_gap_delta": resource_gap_delta,
                                "resource_gap_reduced": bool(resource_gap_reduced),
                                "support_recall_gap": _safe_float(row.get("support_recall_gap")),
                                "false_alarm_burden_gap": false_alarm_gap,
                                "baseline_false_alarm_burden_gap": baseline_false_alarm_gap,
                                "false_alarm_gap_increase": false_alarm_increase,
                                "total_support_recall": total_support,
                                "baseline_total_support_recall": baseline_total_support,
                                "total_support_recall_loss": support_loss,
                                "resource_gap_cap_ok": bool(resource_cap_ok),
                                "support_recall_loss_ok": bool(support_loss_ok),
                                "false_alarm_gap_increase_ok": bool(false_alarm_ok),
                                "passes_constraints": passes,
                            }
                        )
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows).sort_values(setting_cols + ["policy", "resource_gap_cap"]).reset_index(drop=True)


def frontier_summary_rows(rows: pd.DataFrame) -> pd.DataFrame:
    """Summarize how often each policy finds low-cost constrained improvements."""
    if rows.empty:
        return pd.DataFrame()
    rows = rows.copy()
    for col, default in [
        ("heldout_module", ""),
        ("selected_capacity_ok", True),
        ("resource_share_gap_delta", 0.0),
        ("total_support_recall_loss", 0.0),
        ("false_alarm_gap_increase", 0.0),
    ]:
        if col not in rows.columns:
            rows[col] = default
    setting_cols = [col for col in SETTING_COLUMNS if col in rows.columns]
    if setting_cols:
        rows["setting_key"] = rows[setting_cols].astype(str).agg("|".join, axis=1)
    else:
        rows["setting_key"] = rows.index.astype(str)
    grouped = rows.groupby("policy", dropna=False)
    out = grouped.agg(
        n_frontier_rows=("policy", "size"),
        n_settings=("setting_key", "nunique"),
        constraint_passes=("passes_constraints", "sum"),
        resource_gap_reduced=("resource_gap_reduced", "sum"),
        capacity_ok_rows=("selected_capacity_ok", "sum"),
        mean_resource_share_gap_delta=("resource_share_gap_delta", "mean"),
        mean_total_support_recall_loss=("total_support_recall_loss", "mean"),
        mean_false_alarm_gap_increase=("false_alarm_gap_increase", "mean"),
    ).reset_index()
    out["constraint_pass_share"] = out["constraint_passes"] / out["n_frontier_rows"].replace(0, pd.NA)
    out["resource_reduction_share"] = out["resource_gap_reduced"] / out["n_frontier_rows"].replace(0, pd.NA)
    out["capacity_ok_share"] = out["capacity_ok_rows"] / out["n_frontier_rows"].replace(0, pd.NA)
    return out.sort_values(["constraint_pass_share", "mean_total_support_recall_loss"], ascending=[False, True]).reset_index(drop=True)


def _rating_from_share(share: float) -> str:
    if pd.isna(share):
        return "Reject"
    if share >= 0.50:
        return "Strong"
    if share >= 0.25:
        return "Medium"
    if share > 0:
        return "Weak"
    return "Reject"


def frontier_strength_rows(summary: pd.DataFrame) -> pd.DataFrame:
    """Rate whether constrained policies provide a broad low-cost repair or boundary evidence."""
    if summary.empty:
        return pd.DataFrame(
            [
                {
                    "candidate_claim": "phase15_low_cost_allocation_repair",
                    "rating": "Reject",
                    "evidence": "no_frontier_rows",
                    "next_action": "Run the constrained frontier script after allocation-method screen policy outputs exist.",
                }
            ]
        )
    best = summary.sort_values(["constraint_pass_share", "mean_total_support_recall_loss"], ascending=[False, True]).iloc[0]
    best_share = float(best["constraint_pass_share"])
    best_policy = str(best["policy"])
    repair_rating = _rating_from_share(best_share)
    tradeoff_rating = "Strong" if best_share < 0.25 else "Medium" if best_share < 0.50 else "Weak"
    evidence = (
        f"best_policy={best_policy}; constraint_pass_share={best_share:.3f}; "
        f"mean_resource_delta={float(best['mean_resource_share_gap_delta']):.3f}; "
        f"mean_support_loss={float(best['mean_total_support_recall_loss']):.3f}; "
        f"mean_false_alarm_gap_increase={float(best['mean_false_alarm_gap_increase']):.3f}"
    )
    return pd.DataFrame(
        [
            {
                "candidate_claim": "phase15_low_cost_allocation_repair",
                "rating": repair_rating,
                "evidence": evidence,
                "next_action": "Use as a method contribution only if Medium/Strong and substantively stable across policies and settings.",
            },
            {
                "candidate_claim": "phase15_constrained_allocation_tradeoff_boundary",
                "rating": tradeoff_rating,
                "evidence": evidence,
                "next_action": "If Medium/Strong, frame constrained allocation as a fairness-utility frontier rather than a clean repair.",
            },
        ]
    )


def _report_text(
    *,
    input_path: Path,
    rows_path: Path,
    summary_path: Path,
    strength_path: Path,
    summary: pd.DataFrame,
    strength: pd.DataFrame,
) -> str:
    lines = [
        "# EXP-15 Constrained Support-Allocation Frontier",
        "",
        "## Purpose",
        "Test whether allocation policies can reduce support-resource gaps while preserving top-k capacity, total support recall, and false-alarm burden constraints.",
        "",
        "## Inputs",
        f"- `{input_path.relative_to(ROOT)}`",
        "",
        "## Outputs",
        f"- `{rows_path.relative_to(ROOT)}`",
        f"- `{summary_path.relative_to(ROOT)}`",
        f"- `{strength_path.relative_to(ROOT)}`",
        "",
        "## Policy Frontier Summary",
        markdown_table(summary),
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
            "A policy is treated as a low-cost repair only when it meets all three constraints: bounded resource-share gap, bounded total support-recall loss, and bounded false-alarm burden gap increase without exceeding top-k capacity.",
            "",
            "## Current Contribution Use",
            "If low-cost passes are sparse, the result strengthens the constrained allocation frontier novelty route as a constrained fairness-utility tradeoff audit rather than a new allocation algorithm.",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> None:
    args = parse_args()
    ensure_project_dirs(ROOT)
    tag = args.tag or datetime.now().strftime("%Y%m%d_%H%M%S")
    exp_id = f"exp_15_constrained_support_allocation_frontier_{tag}"

    input_path = ROOT / args.results
    results = pd.read_csv(input_path)
    rows = frontier_rows(
        results,
        resource_gap_caps=args.resource_gap_caps,
        support_recall_loss_caps=args.support_recall_loss_caps,
        false_alarm_gap_increase_caps=args.false_alarm_gap_increase_caps,
    )
    summary = frontier_summary_rows(rows)
    strength = frontier_strength_rows(summary)

    rows_path = ROOT / "results" / "tables" / f"{exp_id}_rows.csv"
    summary_path = ROOT / "results" / "tables" / f"{exp_id}_summary.csv"
    strength_path = ROOT / "results" / "tables" / f"{exp_id}_strength.csv"
    report_path = ROOT / "docs" / "experiments" / "exp_15_constrained_support_allocation_frontier.md"

    write_csv(rows, rows_path)
    write_csv(summary, summary_path)
    write_csv(strength, strength_path)
    report_path.write_text(
        _report_text(
            input_path=input_path,
            rows_path=rows_path,
            summary_path=summary_path,
            strength_path=strength_path,
            summary=summary,
            strength=strength,
        ),
        encoding="utf-8",
    )

    signal = "constrained allocation frontier"
    tradeoff = strength[strength["candidate_claim"] == "phase15_constrained_allocation_tradeoff_boundary"]
    if not tradeoff.empty and tradeoff.iloc[0]["rating"] == "Strong":
        signal = "strong allocation tradeoff boundary"
    append_registry(
        ROOT / "docs" / "experiments" / "experiment_registry.md",
        exp_id,
        "constrained allocation frontier",
        "complete",
        signal,
        [
            str(rows_path.relative_to(ROOT)),
            str(summary_path.relative_to(ROOT)),
            str(strength_path.relative_to(ROOT)),
            str(report_path.relative_to(ROOT)),
        ],
        "Evaluates whether allocation policies meet explicit resource, support-recall, and false-alarm constraints.",
    )
    print(f"Wrote {rows_path.relative_to(ROOT)}")
    print(f"Wrote {summary_path.relative_to(ROOT)}")
    print(f"Wrote {strength_path.relative_to(ROOT)}")
    print(f"Wrote {report_path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
