#!/usr/bin/env python3
"""Build a capacity-sensitivity audit from constrained frontier outputs."""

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

CAPACITY_LABELS = {
    0.05: "severely scarce support list",
    0.10: "scarce advising list",
    0.20: "moderate outreach list",
    0.30: "broad monitoring list",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--oulad-frontier",
        default="results/tables/exp_15_constrained_support_allocation_frontier_v1_rows.csv",
        help="OULAD constrained-frontier rows.",
    )
    parser.add_argument(
        "--uci-frontier",
        default="results/tables/exp_16_uci_protocol_transfer_v1_frontier_rows.csv",
        help="UCI protocol-transfer constrained-frontier rows.",
    )
    parser.add_argument("--tag", default=None)
    return parser.parse_args()


def capacity_label(k: float) -> str:
    """Return an education-facing capacity scenario label for a top-k share."""
    rounded = round(float(k), 2)
    return CAPACITY_LABELS.get(rounded, f"top {int(round(rounded * 100))}% support list")


def _setting_key(frame: pd.DataFrame) -> pd.Series:
    columns = [col for col in SETTING_COLUMNS if col in frame.columns]
    if not columns:
        return frame.index.astype(str)
    return frame[columns].astype(str).agg("|".join, axis=1)


def _mean_bool(series: pd.Series) -> float:
    if series.empty:
        return float("nan")
    return float(series.astype(bool).mean())


def capacity_sensitivity_rows(frontier: pd.DataFrame, *, dataset: str) -> pd.DataFrame:
    """Summarise constrained-frontier behaviour by dataset, top-k capacity, and policy."""
    if frontier.empty:
        return pd.DataFrame()
    frame = frontier.copy()
    frame["setting_key"] = _setting_key(frame)
    frame["k"] = frame["k"].astype(float).round(2)
    rows: list[dict[str, Any]] = []
    for (k, policy), part in frame.groupby(["k", "policy"], dropna=False):
        pass_share = _mean_bool(part["passes_constraints"])
        if pass_share >= 0.50:
            interpretation = "frequent low-cost pass under tested constraints"
        elif pass_share >= 0.25:
            interpretation = "conditional low-cost pass under tested constraints"
        elif pass_share > 0:
            interpretation = "scarce low-cost pass; tradeoff boundary remains visible"
        else:
            interpretation = "no low-cost pass under tested constraints"
        rows.append(
            {
                "dataset": dataset,
                "k": float(k),
                "capacity_scenario": capacity_label(float(k)),
                "policy": str(policy),
                "n_frontier_rows": int(len(part)),
                "n_settings": int(part["setting_key"].nunique()),
                "constraint_passes": int(part["passes_constraints"].astype(bool).sum()),
                "constraint_pass_share": pass_share,
                "resource_reduction_share": _mean_bool(part["resource_gap_reduced"]),
                "capacity_ok_share": _mean_bool(part["selected_capacity_ok"]),
                "mean_resource_share_gap_delta": float(part["resource_share_gap_delta"].mean()),
                "mean_total_support_recall_loss": float(part["total_support_recall_loss"].mean()),
                "mean_false_alarm_gap_increase": float(part["false_alarm_gap_increase"].mean()),
                "interpretation": interpretation,
            }
        )
    return (
        pd.DataFrame(rows)
        .sort_values(["dataset", "k", "constraint_pass_share", "mean_total_support_recall_loss"], ascending=[True, True, False, True])
        .reset_index(drop=True)
    )


def best_capacity_rows(summary: pd.DataFrame) -> pd.DataFrame:
    """Keep the best-performing policy for each dataset and top-k capacity."""
    if summary.empty:
        return pd.DataFrame()
    return (
        summary.sort_values(
            ["dataset", "k", "constraint_pass_share", "mean_total_support_recall_loss", "mean_false_alarm_gap_increase"],
            ascending=[True, True, False, True, True],
        )
        .groupby(["dataset", "k"], dropna=False)
        .head(1)
        .reset_index(drop=True)
    )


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


def capacity_strength_rows(best_rows: pd.DataFrame) -> pd.DataFrame:
    """Rate operational grounding, low-cost repair, and tradeoff-boundary evidence."""
    if best_rows.empty:
        return pd.DataFrame(
            [
                {
                    "candidate_claim": "phase18_capacity_sensitivity_grounding",
                    "rating": "Reject",
                    "evidence": "no_capacity_rows",
                    "next_action": "Run the capacity-sensitivity audit after constrained allocation frontier and external protocol-transfer audit frontier rows exist.",
                }
            ]
        )
    datasets = sorted(best_rows["dataset"].dropna().astype(str).unique())
    k_values = sorted(round(float(value), 2) for value in best_rows["k"].dropna().unique())
    has_all_capacity_labels = set(CAPACITY_LABELS).issubset(set(k_values))
    grounding_rating = "Strong" if has_all_capacity_labels and len(datasets) >= 2 else "Medium" if has_all_capacity_labels else "Weak"
    oulad = best_rows[best_rows["dataset"] == "OULAD"]
    oulad_max_pass = float(oulad["constraint_pass_share"].max()) if not oulad.empty else float("nan")
    oulad_min_pass = float(oulad["constraint_pass_share"].min()) if not oulad.empty else float("nan")
    oulad_mean_pass = float(oulad["constraint_pass_share"].mean()) if not oulad.empty else float("nan")
    oulad_low_capacity_count = int((oulad["constraint_pass_share"] < 0.25).sum()) if not oulad.empty else 0
    repair_rating = _rating_from_share(oulad_mean_pass)
    if not oulad.empty and oulad_mean_pass < 0.25 and oulad_low_capacity_count >= 3:
        tradeoff_rating = "Strong"
    elif not oulad.empty and oulad_mean_pass < 0.50:
        tradeoff_rating = "Medium"
    else:
        tradeoff_rating = "Weak"
    evidence_bits = [
        f"datasets={','.join(datasets)}",
        f"k_values={','.join(f'{k:.2f}' for k in k_values)}",
        f"oulad_mean_best_pass={oulad_mean_pass:.3f}" if pd.notna(oulad_mean_pass) else "oulad_mean_best_pass=NA",
        f"oulad_max_best_pass={oulad_max_pass:.3f}" if pd.notna(oulad_max_pass) else "oulad_max_best_pass=NA",
        f"oulad_min_best_pass={oulad_min_pass:.3f}" if pd.notna(oulad_min_pass) else "oulad_min_best_pass=NA",
        f"oulad_low_capacity_count={oulad_low_capacity_count}",
    ]
    evidence = "; ".join(evidence_bits)
    return pd.DataFrame(
        [
            {
                "candidate_claim": "phase18_capacity_sensitivity_grounding",
                "rating": grounding_rating,
                "evidence": evidence,
                "next_action": "Use to make top-k support-list scenarios operational rather than abstract.",
            },
            {
                "candidate_claim": "phase18_low_cost_repair_by_capacity",
                "rating": repair_rating,
                "evidence": evidence,
                "next_action": "Use only if Medium/Strong; otherwise preserve negative repair language.",
            },
            {
                "candidate_claim": "phase18_capacity_tradeoff_boundary",
                "rating": tradeoff_rating,
                "evidence": evidence,
                "next_action": "Use to support the constrained fairness-utility frontier and capacity-boundary claim.",
            },
        ]
    )


def capacity_sensitivity_table_from_sources(best_rows: pd.DataFrame) -> pd.DataFrame:
    """Build a compact publication-ready supplementary table from best capacity rows."""
    if best_rows.empty:
        return pd.DataFrame()
    rows = []
    for _, row in best_rows.sort_values(["dataset", "k"]).iterrows():
        rows.append(
            {
                "Dataset": row["dataset"],
                "Capacity scenario": row["capacity_scenario"],
                "Top-k list": f"{int(round(float(row['k']) * 100))}%",
                "Best constrained policy": row["policy"],
                "Constraint-pass share": round(float(row["constraint_pass_share"]), 3),
                "Mean resource-gap delta (pp)": round(float(row["mean_resource_share_gap_delta"]) * 100, 1),
                "Mean support-recall loss (pp)": round(float(row["mean_total_support_recall_loss"]) * 100, 1),
                "Mean false-alarm gap increase (pp)": round(float(row["mean_false_alarm_gap_increase"]) * 100, 1),
                "Interpretation": row["interpretation"],
            }
        )
    return pd.DataFrame(rows)


def _report_text(
    *,
    oulad_path: Path,
    uci_path: Path,
    summary_path: Path,
    best_path: Path,
    strength_path: Path,
    paper_table_path: Path,
    summary: pd.DataFrame,
    best: pd.DataFrame,
    strength: pd.DataFrame,
) -> str:
    return (
        "# EXP-18 Capacity-Sensitivity Support-Allocation Audit\n\n"
        "## Purpose\n"
        "Translate abstract top-k support lists into operational capacity scenarios and test whether constrained allocation repairs remain stable across capacity levels.\n\n"
        "## Inputs\n"
        f"- `{oulad_path.relative_to(ROOT)}`\n"
        f"- `{uci_path.relative_to(ROOT)}`\n\n"
        "## Outputs\n"
        f"- `{summary_path.relative_to(ROOT)}`\n"
        f"- `{best_path.relative_to(ROOT)}`\n"
        f"- `{strength_path.relative_to(ROOT)}`\n"
        f"- `{paper_table_path.relative_to(ROOT)}`\n\n"
        "## Capacity Summary\n"
        f"{markdown_table(summary)}\n"
        "## Best Policy By Capacity\n"
        f"{markdown_table(best)}\n"
        "## Strength Ratings\n"
        f"{markdown_table(strength)}\n"
        "## Interpretation Rule\n"
        "This is operational grounding and sensitivity evidence. It does not observe real adviser capacity or intervention outcomes. A low-cost repair requires stable constraint passes across support capacities; otherwise the result supports a fairness-utility tradeoff boundary.\n"
    )


def main() -> None:
    args = parse_args()
    ensure_project_dirs(ROOT)
    tag = args.tag or "v1"
    out_dir = ROOT / "results" / "tables"
    paper_dir = ROOT / "results" / "paper_tables"
    docs_dir = ROOT / "docs" / "experiments"
    out_dir.mkdir(parents=True, exist_ok=True)
    paper_dir.mkdir(parents=True, exist_ok=True)
    docs_dir.mkdir(parents=True, exist_ok=True)

    oulad_path = ROOT / args.oulad_frontier
    uci_path = ROOT / args.uci_frontier
    oulad = pd.read_csv(oulad_path)
    uci = pd.read_csv(uci_path)
    summary = pd.concat(
        [
            capacity_sensitivity_rows(oulad, dataset="OULAD"),
            capacity_sensitivity_rows(uci, dataset="UCI"),
        ],
        ignore_index=True,
    )
    best = best_capacity_rows(summary)
    strength = capacity_strength_rows(best)
    paper_table = capacity_sensitivity_table_from_sources(best)

    summary_path = out_dir / f"exp_18_capacity_sensitivity_audit_{tag}_summary.csv"
    best_path = out_dir / f"exp_18_capacity_sensitivity_audit_{tag}_best_by_capacity.csv"
    strength_path = out_dir / f"exp_18_capacity_sensitivity_audit_{tag}_strength.csv"
    paper_table_path = paper_dir / "table_s07_capacity_sensitivity.csv"
    paper_table_md_path = paper_dir / "table_s07_capacity_sensitivity.md"
    doc_path = docs_dir / "exp_18_capacity_sensitivity_audit.md"

    write_csv(summary, summary_path)
    write_csv(best, best_path)
    write_csv(strength, strength_path)
    write_csv(paper_table, paper_table_path)
    paper_table_md_path.write_text(markdown_table(paper_table), encoding="utf-8")
    doc_path.write_text(
        _report_text(
            oulad_path=oulad_path,
            uci_path=uci_path,
            summary_path=summary_path,
            best_path=best_path,
            strength_path=strength_path,
            paper_table_path=paper_table_path,
            summary=summary,
            best=best,
            strength=strength,
        ),
        encoding="utf-8",
    )
    append_registry(
        ROOT / "docs" / "experiments" / "experiment_registry.md",
        experiment_id=f"exp_18_capacity_sensitivity_audit_{tag}",
        analysis_stage="capacity-sensitivity audit",
        status="complete",
        contribution_signal="capacity-grounded tradeoff boundary",
        outputs=[
            str(summary_path.relative_to(ROOT)),
            str(best_path.relative_to(ROOT)),
            str(strength_path.relative_to(ROOT)),
            str(paper_table_path.relative_to(ROOT)),
            str(doc_path.relative_to(ROOT)),
        ],
        notes=(
            "Maps top-k support lists to capacity scenarios and checks whether constrained allocation repairs "
            "remain low-cost across OULAD and UCI frontier rows."
        ),
    )
    print(f"Wrote {summary_path.relative_to(ROOT)}")
    print(f"Wrote {best_path.relative_to(ROOT)}")
    print(f"Wrote {strength_path.relative_to(ROOT)}")
    print(f"Wrote {paper_table_path.relative_to(ROOT)}")
    print(f"Wrote {doc_path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
