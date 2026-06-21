#!/usr/bin/env python3
"""Diagnose whether resource-share gaps are size artifacts or selection effects."""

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


SETTING_KEYS = ["label", "window", "heldout_module", "model", "feature_set", "group_column", "k"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--topk-files",
        nargs="+",
        default=[
            "results/tables/exp_11_metric_mismatch_stress_test_label_window_v1_topk.csv",
            "results/tables/exp_11_metric_mismatch_stress_test_group_prior_v1_topk.csv",
            "results/tables/exp_11_metric_mismatch_stress_test_group_safe_education_v1_topk.csv",
        ],
    )
    parser.add_argument("--labels", nargs="+", default=["unsuccessful", "withdrawal"])
    parser.add_argument("--tag", default=None)
    return parser.parse_args()


def _read_topk(path: Path, labels: list[str]) -> tuple[str, pd.DataFrame]:
    frame = pd.read_csv(path)
    if labels and "label" in frame.columns:
        frame = frame[frame["label"].isin(labels)].copy()
    group_definition = str(frame["group_column"].dropna().iloc[0]) if not frame.empty else path.stem
    return group_definition, frame


def _idx_value(part: pd.DataFrame, column: str, idx_func: str) -> tuple[str, float]:
    values = part[column].astype(float)
    idx = values.idxmax() if idx_func == "max" else values.idxmin()
    return str(part.loc[idx, "group"]), float(values.loc[idx])


def resource_share_mechanism_rows(topk_frames: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Return one mechanism diagnostic row per group definition and top-k setting."""
    rows: list[dict[str, Any]] = []
    for group_definition, frame in topk_frames.items():
        if frame.empty:
            continue
        keys = [key for key in SETTING_KEYS if key in frame.columns]
        for setting_values, part in frame.groupby(keys, dropna=False):
            if len(part) < 2:
                continue
            part = part.copy()
            part["group_size_share"] = part["n"].astype(float) / float(part["n"].astype(float).sum())
            total_benefit = float(part["benefit_count"].astype(float).sum()) if "benefit_count" in part.columns else 0.0
            if total_benefit > 0:
                part["benefit_share"] = part["benefit_count"].astype(float) / total_benefit
            else:
                part["benefit_share"] = float("nan")

            resource_max_group, resource_max = _idx_value(part, "resource_share", "max")
            resource_min_group, resource_min = _idx_value(part, "resource_share", "min")
            size_max_group, size_max = _idx_value(part, "group_size_share", "max")
            size_min_group, size_min = _idx_value(part, "group_size_share", "min")
            selected_rate_max_group, selected_rate_max = _idx_value(part, "selected_rate", "max")
            selected_rate_min_group, selected_rate_min = _idx_value(part, "selected_rate", "min")
            base_rate_max_group, base_rate_max = _idx_value(part, "base_rate", "max")
            base_rate_min_group, base_rate_min = _idx_value(part, "base_rate", "min")

            if part["benefit_share"].notna().any():
                benefit_max_group, benefit_max = _idx_value(part, "benefit_share", "max")
                benefit_min_group, benefit_min = _idx_value(part, "benefit_share", "min")
                benefit_gap = benefit_max - benefit_min
            else:
                benefit_max_group = ""
                benefit_min_group = ""
                benefit_gap = float("nan")

            setting = dict(zip(keys, setting_values if isinstance(setting_values, tuple) else (setting_values,)))
            resource_gap = resource_max - resource_min
            size_gap = size_max - size_min
            selected_rate_gap = selected_rate_max - selected_rate_min
            base_rate_gap = base_rate_max - base_rate_min
            rows.append(
                {
                    "group_definition": group_definition,
                    **setting,
                    "n_groups": int(len(part)),
                    "total_n": float(part["n"].astype(float).sum()),
                    "selected_n": float(part["selected_n"].astype(float).iloc[0]),
                    "resource_share_gap": resource_gap,
                    "group_size_share_gap": size_gap,
                    "selected_rate_gap": selected_rate_gap,
                    "base_rate_gap": base_rate_gap,
                    "benefit_share_gap": benefit_gap,
                    "resource_gap_minus_size_gap": resource_gap - size_gap,
                    "resource_exceeds_size_by_5pp": bool((resource_gap - size_gap) >= 0.05),
                    "benefit_gap_high": bool(pd.notna(benefit_gap) and benefit_gap >= 0.10),
                    "resource_max_group": resource_max_group,
                    "resource_min_group": resource_min_group,
                    "size_max_group": size_max_group,
                    "size_min_group": size_min_group,
                    "selected_rate_max_group": selected_rate_max_group,
                    "selected_rate_min_group": selected_rate_min_group,
                    "base_rate_max_group": base_rate_max_group,
                    "base_rate_min_group": base_rate_min_group,
                    "benefit_max_group": benefit_max_group,
                    "benefit_min_group": benefit_min_group,
                    "resource_max_is_largest_group": bool(resource_max_group == size_max_group),
                    "resource_max_is_highest_selected_rate": bool(resource_max_group == selected_rate_max_group),
                    "resource_max_is_highest_base_rate": bool(resource_max_group == base_rate_max_group),
                    "resource_max_is_highest_benefit_share": bool(resource_max_group == benefit_max_group),
                }
            )
    return pd.DataFrame(rows)


def resource_share_mechanism_summary_rows(rows: pd.DataFrame) -> pd.DataFrame:
    """Summarize mechanism diagnostics by group definition."""
    if rows.empty:
        return pd.DataFrame()
    summary_rows: list[dict[str, Any]] = []
    for group_definition, part in rows.groupby("group_definition", dropna=False):
        summary_rows.append(
            {
                "group_definition": group_definition,
                "n_settings": int(len(part)),
                "mean_resource_share_gap": float(part["resource_share_gap"].mean()),
                "mean_group_size_share_gap": float(part["group_size_share_gap"].mean()),
                "mean_selected_rate_gap": float(part["selected_rate_gap"].mean()),
                "mean_base_rate_gap": float(part["base_rate_gap"].mean()),
                "mean_benefit_share_gap": float(part["benefit_share_gap"].mean()),
                "mean_resource_gap_minus_size_gap": float(part["resource_gap_minus_size_gap"].mean()),
                "share_resource_exceeds_size_by_5pp": float(part["resource_exceeds_size_by_5pp"].mean()),
                "share_resource_max_largest_group": float(part["resource_max_is_largest_group"].mean()),
                "share_resource_max_highest_selected_rate": float(part["resource_max_is_highest_selected_rate"].mean()),
                "share_resource_max_highest_base_rate": float(part["resource_max_is_highest_base_rate"].mean()),
                "share_resource_max_highest_benefit_share": float(part["resource_max_is_highest_benefit_share"].mean()),
                "share_benefit_gap_high": float(part["benefit_gap_high"].mean()),
            }
        )
    return pd.DataFrame(summary_rows)


def _rating_from_share(value: float, strong: float = 0.75, medium: float = 0.50) -> str:
    if value >= strong:
        return "Strong"
    if value >= medium:
        return "Medium"
    return "Weak"


def resource_share_mechanism_strength_rows(summary: pd.DataFrame) -> pd.DataFrame:
    """Rate artifact and allocation-mechanism evidence from mechanism summaries."""
    if summary.empty:
        return pd.DataFrame(
            [
                {
                    "candidate_claim": "resource_share_mechanism",
                    "rating": "Reject",
                    "evidence": "summary_empty",
                    "next_action": "Generate top-k resource-share mechanism rows.",
                }
            ]
        )
    rows: list[dict[str, str]] = []
    for _, row in summary.iterrows():
        group_definition = str(row["group_definition"])
        exceeds = float(row["share_resource_exceeds_size_by_5pp"])
        largest = float(row["share_resource_max_largest_group"])
        selected = float(row["share_resource_max_highest_selected_rate"])
        benefit = float(row["share_benefit_gap_high"])

        not_size_rating = "Strong" if exceeds >= 0.75 and selected >= 0.75 else "Medium" if exceeds >= 0.50 or selected >= 0.50 else "Weak"
        size_risk_rating = "Strong" if largest >= 0.75 and exceeds <= 0.50 else "Medium" if largest >= 0.50 else "Weak"
        benefit_rating = _rating_from_share(benefit)

        base_evidence = (
            f"n_settings={int(row['n_settings'])}; "
            f"share_exceeds_size={exceeds:.3f}; "
            f"share_resource_max_largest={largest:.3f}; "
            f"share_resource_max_selected_rate={selected:.3f}; "
            f"share_benefit_gap_high={benefit:.3f}"
        )
        rows.extend(
            [
                {
                    "candidate_claim": f"resource_share_not_pure_size_artifact_{group_definition}",
                    "rating": not_size_rating,
                    "evidence": base_evidence,
                    "next_action": "If Strong/Medium, inspect selected-rate and benefit-share pathways before upgrading the contribution.",
                },
                {
                    "candidate_claim": f"resource_share_size_artifact_risk_{group_definition}",
                    "rating": size_risk_rating,
                    "evidence": base_evidence,
                    "next_action": "If Strong, downgrade resource-share evidence unless a non-size mechanism is found.",
                },
                {
                    "candidate_claim": f"resource_share_benefit_allocation_boundary_{group_definition}",
                    "rating": benefit_rating,
                    "evidence": base_evidence,
                    "next_action": "If Strong/Medium, test whether resources among unsuccessful students are redistributed in stable ways.",
                },
            ]
        )
    return pd.DataFrame(rows).sort_values("candidate_claim").reset_index(drop=True)


def _read_all(paths: list[str], labels: list[str]) -> dict[str, pd.DataFrame]:
    frames: dict[str, pd.DataFrame] = {}
    for rel in paths:
        group, frame = _read_topk(ROOT / rel, labels)
        frames[group] = frame
    return frames


def _report_text(
    *,
    topk_files: list[str],
    rows_path: Path,
    summary_path: Path,
    strength_path: Path,
    strength: pd.DataFrame,
) -> str:
    strong = strength[strength["rating"] == "Strong"] if not strength.empty else pd.DataFrame()
    medium = strength[strength["rating"] == "Medium"] if not strength.empty else pd.DataFrame()
    weak = strength[strength["rating"] == "Weak"] if not strength.empty else pd.DataFrame()
    lines = [
        "# EXP-12 Resource-Share Mechanism Diagnostics",
        "",
        "## Purpose",
        "Diagnose whether strong resource-share gaps are pure group-size artifacts or reflect selected-rate and benefit-allocation mechanisms.",
        "",
        "## Inputs",
        *[f"- `{path}`" for path in topk_files],
        "",
        "## Outputs",
        f"- `{rows_path.relative_to(ROOT)}`",
        f"- `{summary_path.relative_to(ROOT)}`",
        f"- `{strength_path.relative_to(ROOT)}`",
        "",
        "## Interpretation Rule",
        "A resource-share boundary is not treated as paper-level evidence if it only mirrors group-size share. Strong non-size evidence requires resource-share gaps to exceed group-size-share gaps by at least 5pp in most settings and to align with selected-rate concentration.",
        "",
        "## Strong Evidence",
    ]
    if strong.empty:
        lines.append("- No mechanism claim reached Strong.")
    else:
        for _, row in strong.iterrows():
            lines.append(f"- `{row['candidate_claim']}` is Strong: {row['evidence']}.")
    if not medium.empty:
        lines.append("")
        lines.append("## Medium Evidence")
        for _, row in medium.iterrows():
            lines.append(f"- `{row['candidate_claim']}` is Medium: {row['evidence']}.")
    if not weak.empty:
        lines.append("")
        lines.append("## Weak Or Boundary Evidence")
        for _, row in weak.iterrows():
            lines.append(f"- `{row['candidate_claim']}` is Weak: {row['evidence']}.")
    lines.extend(
        [
            "",
            "## Next Step",
            "If non-size and benefit-allocation evidence is strong, test whether it persists by module/window and whether it can be explained by assessment timing or prior-education composition.",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> None:
    args = parse_args()
    ensure_project_dirs(ROOT)
    tag = args.tag or datetime.now().strftime("%Y%m%d_%H%M%S")
    exp_id = f"exp_12_resource_share_mechanism_{tag}"

    topk_frames = _read_all(args.topk_files, args.labels)
    rows = resource_share_mechanism_rows(topk_frames)
    summary = resource_share_mechanism_summary_rows(rows)
    strength = resource_share_mechanism_strength_rows(summary)

    table_dir = ROOT / "results" / "tables"
    rows_path = table_dir / f"{exp_id}_rows.csv"
    summary_path = table_dir / f"{exp_id}_summary.csv"
    strength_path = table_dir / f"{exp_id}_strength.csv"
    write_csv(rows, rows_path)
    write_csv(summary, summary_path)
    write_csv(strength, strength_path)

    report_path = ROOT / "docs" / "experiments" / "exp_12_resource_share_mechanism.md"
    report_path.write_text(
        _report_text(
            topk_files=args.topk_files,
            rows_path=rows_path,
            summary_path=summary_path,
            strength_path=strength_path,
            strength=strength,
        ),
        encoding="utf-8",
    )

    append_registry(
        ROOT / "docs" / "experiments" / "experiment_registry.md",
        exp_id,
        "resource-share diagnostics audit",
        "complete",
        "resource-share mechanism",
        [
            str(rows_path.relative_to(ROOT)),
            str(summary_path.relative_to(ROOT)),
            str(strength_path.relative_to(ROOT)),
            str(report_path.relative_to(ROOT)),
        ],
        "Diagnoses whether resource-share boundaries are explained by group size, selected-rate concentration, base rates, or benefit allocation.",
    )

    print(f"Wrote {rows_path.relative_to(ROOT)}")
    print(f"Wrote {summary_path.relative_to(ROOT)}")
    print(f"Wrote {strength_path.relative_to(ROOT)}")
    print(f"Wrote {report_path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
