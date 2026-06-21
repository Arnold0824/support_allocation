#!/usr/bin/env python3
"""Summarize group-definition sensitivity for non-primary intervention consequences."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import Any

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data import ensure_project_dirs, write_csv
from src.registry import append_registry


MODEL_SETTING_KEYS = ["label", "window", "heldout_module", "feature_set"]
TOPK_SETTING_KEYS = MODEL_SETTING_KEYS + ["k"]
METRIC_CONFIGS: dict[str, dict[str, Any]] = {
    "support_recall_gap": {"threshold": 0.10, "unit": "topk_setting"},
    "false_alarm_burden_gap": {"threshold": 0.10, "unit": "topk_setting"},
    "resource_share_gap": {"threshold": 0.10, "unit": "topk_setting"},
    "selected_rate_gap": {"threshold": 0.10, "unit": "topk_setting"},
    "standard_calibration_gap_gap": {"threshold": 0.05, "unit": "model_setting"},
    "overall_abs_calibration_gap": {"threshold": 0.05, "unit": "model_setting"},
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--baseline",
        default="results/tables/exp_11_metric_mismatch_stress_test_label_window_v1_mismatch_rows.csv",
        help="Mismatch rows containing raw highest_education results.",
    )
    parser.add_argument(
        "--comparisons",
        nargs="+",
        default=[
            "results/tables/exp_11_metric_mismatch_stress_test_group_prior_v1_mismatch_rows.csv",
            "results/tables/exp_11_metric_mismatch_stress_test_group_safe_education_v1_mismatch_rows.csv",
        ],
        help="Mismatch rows for alternative group definitions.",
    )
    parser.add_argument("--labels", nargs="+", default=["unsuccessful", "withdrawal"])
    parser.add_argument("--tag", default="v1")
    return parser.parse_args()


def _metric_values(frame: pd.DataFrame, metric: str, unit: str) -> pd.Series:
    if metric not in frame.columns:
        return pd.Series(dtype=float)
    work = frame.copy()
    if unit == "model_setting":
        keys = [key for key in MODEL_SETTING_KEYS if key in work.columns]
        work = work.drop_duplicates(keys)
    elif unit == "topk_setting":
        keys = [key for key in TOPK_SETTING_KEYS if key in work.columns]
        work = work.drop_duplicates(keys)
    return work[metric].dropna().astype(float)


def group_consequence_summary_rows(frames: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Summarize consequence-gap magnitudes for each group definition."""
    rows: list[dict[str, Any]] = []
    for group_definition, frame in frames.items():
        for metric, config in METRIC_CONFIGS.items():
            values = _metric_values(frame, metric, config["unit"])
            if values.empty:
                continue
            threshold = float(config["threshold"])
            rows.append(
                {
                    "group_definition": group_definition,
                    "metric": metric,
                    "unit": config["unit"],
                    "threshold": threshold,
                    "n_rows": int(len(values)),
                    "mean_gap": float(values.mean()),
                    "median_gap": float(values.median()),
                    "min_gap": float(values.min()),
                    "max_gap": float(values.max()),
                    "n_ge_threshold": int((values >= threshold).sum()),
                    "share_ge_threshold": float((values >= threshold).mean()),
                    "n_ge_05": int((values >= 0.05).sum()),
                    "n_ge_10": int((values >= 0.10).sum()),
                    "n_ge_15": int((values >= 0.15).sum()),
                }
            )
    return pd.DataFrame(rows)


def compare_group_definitions(summary: pd.DataFrame, baseline: str = "highest_education") -> pd.DataFrame:
    """Compare alternative group definitions against raw highest_education."""
    if summary.empty:
        return pd.DataFrame()
    baseline_rows = summary[summary["group_definition"] == baseline].set_index("metric")
    rows: list[dict[str, Any]] = []
    for _, row in summary[summary["group_definition"] != baseline].iterrows():
        metric = str(row["metric"])
        if metric not in baseline_rows.index:
            continue
        base = baseline_rows.loc[metric]
        baseline_high = int(base["n_ge_threshold"])
        comparison_high = int(row["n_ge_threshold"])
        retained = float(comparison_high / baseline_high) if baseline_high else float("nan")
        rows.append(
            {
                "baseline_group_definition": baseline,
                "comparison_group_definition": row["group_definition"],
                "metric": metric,
                "unit": row["unit"],
                "threshold": float(row["threshold"]),
                "baseline_n_rows": int(base["n_rows"]),
                "comparison_n_rows": int(row["n_rows"]),
                "baseline_mean_gap": float(base["mean_gap"]),
                "comparison_mean_gap": float(row["mean_gap"]),
                "mean_gap_delta": float(row["mean_gap"] - base["mean_gap"]),
                "baseline_max_gap": float(base["max_gap"]),
                "comparison_max_gap": float(row["max_gap"]),
                "baseline_n_ge_threshold": baseline_high,
                "comparison_n_ge_threshold": comparison_high,
                "retained_high_gap_fraction": retained,
                "baseline_share_ge_threshold": float(base["share_ge_threshold"]),
                "comparison_share_ge_threshold": float(row["share_ge_threshold"]),
            }
        )
    return pd.DataFrame(rows)


def _rating(retained: float, comparison_high: int, comparison_share: float) -> str:
    if comparison_high <= 0 or pd.isna(retained):
        return "Reject"
    if retained >= 0.80 and comparison_share >= 0.25:
        return "Strong"
    if retained >= 0.50:
        return "Medium"
    return "Weak"


def group_consequence_strength_rows(comparison: pd.DataFrame) -> pd.DataFrame:
    """Rate whether alternative group definitions retain each boundary pattern."""
    if comparison.empty:
        return pd.DataFrame(
            [
                {
                    "candidate_claim": "group_definition_sensitivity",
                    "rating": "Reject",
                    "evidence": "comparison_empty",
                    "next_action": "Generate group-definition comparison rows before using this claim.",
                }
            ]
        )
    rows: list[dict[str, str]] = []
    for metric, part in comparison.groupby("metric", dropna=False):
        best = part.sort_values(["retained_high_gap_fraction", "comparison_share_ge_threshold"], ascending=False).iloc[0]
        rating = _rating(
            float(best["retained_high_gap_fraction"]),
            int(best["comparison_n_ge_threshold"]),
            float(best["comparison_share_ge_threshold"]),
        )
        rows.append(
            {
                "candidate_claim": f"group_definition_sensitivity_{metric}",
                "rating": rating,
                "evidence": (
                    f"best_group={best['comparison_group_definition']}; "
                    f"baseline_high={int(best['baseline_n_ge_threshold'])}; "
                    f"comparison_high={int(best['comparison_n_ge_threshold'])}; "
                    f"retained={float(best['retained_high_gap_fraction']):.3f}; "
                    f"comparison_share={float(best['comparison_share_ge_threshold']):.3f}"
                ),
                "next_action": (
                    "If Strong/Medium, keep this as group-definition-sensitive boundary evidence; "
                    "if Weak/Reject, avoid using this metric as a stable deployment-boundary consequence."
                ),
            }
        )
    return pd.DataFrame(rows).sort_values("candidate_claim").reset_index(drop=True)


def _read_frame(path: Path, labels: list[str]) -> tuple[str, pd.DataFrame]:
    frame = pd.read_csv(path)
    if labels and "label" in frame.columns:
        frame = frame[frame["label"].isin(labels)].copy()
    group_definition = str(frame["group_column"].dropna().iloc[0]) if "group_column" in frame.columns and not frame.empty else path.stem
    return group_definition, frame


def main() -> None:
    args = parse_args()
    ensure_project_dirs(ROOT)
    exp_id = f"exp_11_group_consequence_sensitivity_{args.tag}"

    frames: dict[str, pd.DataFrame] = {}
    baseline_group, baseline_frame = _read_frame(ROOT / args.baseline, args.labels)
    frames[baseline_group] = baseline_frame
    for rel in args.comparisons:
        group, frame = _read_frame(ROOT / rel, args.labels)
        frames[group] = frame

    summary = group_consequence_summary_rows(frames)
    comparison = compare_group_definitions(summary, baseline=baseline_group)
    strength = group_consequence_strength_rows(comparison)

    table_dir = ROOT / "results" / "tables"
    summary_path = table_dir / f"{exp_id}_summary.csv"
    comparison_path = table_dir / f"{exp_id}_comparison.csv"
    strength_path = table_dir / f"{exp_id}_strength.csv"
    write_csv(summary, summary_path)
    write_csv(comparison, comparison_path)
    write_csv(strength, strength_path)

    report_path = ROOT / "docs" / "experiments" / "exp_11_group_consequence_sensitivity.md"
    report_path.write_text(
        "\n".join(
            [
                "# EXP-11 Group Consequence Sensitivity",
                "",
                "## Purpose",
                "Test whether group-definition sensitivity affects calibration, resource-share, false-alarm burden, and selected-rate gaps, not only support-recall gaps.",
                "",
                "## Inputs",
                f"- `{Path(args.baseline)}`",
                *[f"- `{Path(path)}`" for path in args.comparisons],
                "",
                "## Outputs",
                f"- `{summary_path.relative_to(ROOT)}`",
                f"- `{comparison_path.relative_to(ROOT)}`",
                f"- `{strength_path.relative_to(ROOT)}`",
                "",
                "## Interpretation Rule",
                "Model-setting calibration metrics are deduplicated across k values. Top-k metrics remain k-specific. A coarser group definition retaining at least 80% of raw high-gap rows is rated Strong; retaining at least 50% is Medium.",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    append_registry(
        ROOT / "docs" / "experiments" / "experiment_registry.md",
        exp_id,
        "metric-comparison audit",
        "complete",
        "group consequence boundary",
        [
            str(summary_path.relative_to(ROOT)),
            str(comparison_path.relative_to(ROOT)),
            str(strength_path.relative_to(ROOT)),
            str(report_path.relative_to(ROOT)),
        ],
        "Summarizes whether coarser education-group definitions retain calibration and secondary support-consequence boundaries.",
    )

    print(f"Wrote {summary_path.relative_to(ROOT)}")
    print(f"Wrote {comparison_path.relative_to(ROOT)}")
    print(f"Wrote {strength_path.relative_to(ROOT)}")
    print(f"Wrote {report_path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
