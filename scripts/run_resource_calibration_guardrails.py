#!/usr/bin/env python3
"""Run uncertainty and sample-size guardrails for resource/calibration boundaries."""

from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path
import sys
from typing import Any, Callable

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data import ensure_project_dirs, write_csv
from src.registry import append_registry


MODEL_SETTING_KEYS = ["label", "window", "heldout_module", "model", "feature_set"]
TOPK_SETTING_KEYS = MODEL_SETTING_KEYS + ["k"]
METRIC_CONFIGS: dict[str, dict[str, Any]] = {
    "resource_share_gap": {"threshold": 0.10, "unit": "topk_setting"},
    "standard_calibration_gap_gap": {"threshold": 0.05, "unit": "model_setting"},
    "overall_abs_calibration_gap": {"threshold": 0.05, "unit": "model_setting"},
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mismatch-files",
        nargs="+",
        default=[
            "results/tables/exp_11_metric_mismatch_stress_test_label_window_v1_mismatch_rows.csv",
            "results/tables/exp_11_metric_mismatch_stress_test_group_prior_v1_mismatch_rows.csv",
            "results/tables/exp_11_metric_mismatch_stress_test_group_safe_education_v1_mismatch_rows.csv",
        ],
    )
    parser.add_argument(
        "--topk-files",
        nargs="+",
        default=[
            "results/tables/exp_11_metric_mismatch_stress_test_label_window_v1_topk.csv",
            "results/tables/exp_11_metric_mismatch_stress_test_group_prior_v1_topk.csv",
            "results/tables/exp_11_metric_mismatch_stress_test_group_safe_education_v1_topk.csv",
        ],
    )
    parser.add_argument(
        "--standard-gap-files",
        nargs="+",
        default=[
            "results/tables/exp_11_metric_mismatch_stress_test_label_window_v1_standard_gaps.csv",
            "results/tables/exp_11_metric_mismatch_stress_test_group_prior_v1_standard_gaps.csv",
            "results/tables/exp_11_metric_mismatch_stress_test_group_safe_education_v1_standard_gaps.csv",
        ],
    )
    parser.add_argument("--labels", nargs="+", default=["unsuccessful", "withdrawal"])
    parser.add_argument("--n-bootstrap", type=int, default=1000)
    parser.add_argument("--ci", type=float, default=0.95)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--min-group-n", type=int, default=80)
    parser.add_argument("--min-selected-n", type=int, default=20)
    parser.add_argument("--tag", default=None)
    return parser.parse_args()


def _group_name(frame: pd.DataFrame, fallback: str) -> str:
    if "group_column" in frame.columns and not frame.empty:
        return str(frame["group_column"].dropna().iloc[0])
    return fallback


def _read_grouped_frame(path: Path, labels: list[str]) -> tuple[str, pd.DataFrame]:
    frame = pd.read_csv(path)
    if labels and "label" in frame.columns:
        frame = frame[frame["label"].isin(labels)].copy()
    return _group_name(frame, path.stem), frame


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


def _bootstrap_interval(
    values: np.ndarray,
    *,
    n_bootstrap: int,
    ci: float,
    rng: np.random.Generator,
    statistic: Callable[[np.ndarray], float],
) -> tuple[float, float]:
    if len(values) == 0:
        return float("nan"), float("nan")
    if len(values) == 1 or n_bootstrap <= 1:
        point = float(statistic(values))
        return point, point
    stats = np.empty(n_bootstrap, dtype=float)
    for idx in range(n_bootstrap):
        sample = values[rng.integers(0, len(values), size=len(values))]
        stats[idx] = statistic(sample)
    alpha = (1.0 - ci) / 2.0
    return float(np.quantile(stats, alpha)), float(np.quantile(stats, 1.0 - alpha))


def metric_uncertainty_rows(
    frames: dict[str, pd.DataFrame],
    *,
    n_bootstrap: int = 1000,
    seed: int = 42,
    ci: float = 0.95,
) -> pd.DataFrame:
    """Compute setting-level bootstrap uncertainty for boundary metrics."""
    rng = np.random.default_rng(seed)
    rows: list[dict[str, Any]] = []
    for group_definition, frame in frames.items():
        for metric, config in METRIC_CONFIGS.items():
            values = _metric_values(frame, metric, str(config["unit"]))
            if values.empty:
                continue
            threshold = float(config["threshold"])
            gap_values = values.to_numpy(dtype=float)
            high_flags = (gap_values >= threshold).astype(float)
            mean_low, mean_high = _bootstrap_interval(
                gap_values,
                n_bootstrap=n_bootstrap,
                ci=ci,
                rng=rng,
                statistic=lambda arr: float(np.mean(arr)),
            )
            share_low, share_high = _bootstrap_interval(
                high_flags,
                n_bootstrap=n_bootstrap,
                ci=ci,
                rng=rng,
                statistic=lambda arr: float(np.mean(arr)),
            )
            rows.append(
                {
                    "group_definition": group_definition,
                    "metric": metric,
                    "unit": config["unit"],
                    "threshold": threshold,
                    "n_settings": int(len(gap_values)),
                    "mean_gap": float(np.mean(gap_values)),
                    "mean_gap_ci_low": mean_low,
                    "mean_gap_ci_high": mean_high,
                    "median_gap": float(np.median(gap_values)),
                    "min_gap": float(np.min(gap_values)),
                    "max_gap": float(np.max(gap_values)),
                    "n_ge_threshold": int(high_flags.sum()),
                    "share_ge_threshold": float(np.mean(high_flags)),
                    "share_ge_threshold_ci_low": share_low,
                    "share_ge_threshold_ci_high": share_high,
                }
            )
    return pd.DataFrame(rows)


def _setting_match(frame: pd.DataFrame, row: pd.Series, keys: list[str]) -> pd.Series:
    mask = pd.Series(True, index=frame.index)
    for key in keys:
        if key in frame.columns and key in row.index:
            mask &= frame[key] == row[key]
    return mask


def _topk_group_lookup(topk: pd.DataFrame, row: pd.Series, group: str, include_k: bool) -> pd.Series | None:
    keys = TOPK_SETTING_KEYS if include_k else MODEL_SETTING_KEYS
    part = topk[_setting_match(topk, row, [key for key in keys if key in topk.columns])]
    part = part[part["group"].astype(str) == str(group)]
    if part.empty:
        return None
    return part.iloc[0]


def _selected_count(group_row: pd.Series | None) -> float:
    if group_row is None:
        return float("nan")
    if "resource_share" in group_row.index and "selected_n" in group_row.index:
        return float(group_row["resource_share"]) * float(group_row["selected_n"])
    if "selected_rate" in group_row.index and "n" in group_row.index:
        return float(group_row["selected_rate"]) * float(group_row["n"])
    return float("nan")


def sample_guardrail_detail_rows(
    frames: dict[str, pd.DataFrame],
    topk_frames: dict[str, pd.DataFrame],
    standard_gap_frames: dict[str, pd.DataFrame],
    *,
    min_group_n: int = 80,
    min_selected_n: int = 20,
) -> pd.DataFrame:
    """Attach denominator and selected-capacity guardrails to boundary rows."""
    rows: list[dict[str, Any]] = []
    for group_definition, mismatch in frames.items():
        topk = topk_frames.get(group_definition, pd.DataFrame())
        standard_gaps = standard_gap_frames.get(group_definition, pd.DataFrame())
        if not mismatch.empty and not topk.empty:
            for _, row in mismatch.dropna(subset=["resource_share_gap"]).iterrows():
                max_group = row.get("resource_share_max_group", "")
                min_group = row.get("resource_share_min_group", "")
                max_row = _topk_group_lookup(topk, row, str(max_group), include_k=True)
                min_row = _topk_group_lookup(topk, row, str(min_group), include_k=True)
                max_n = float(max_row["n"]) if max_row is not None else float("nan")
                min_n = float(min_row["n"]) if min_row is not None else float("nan")
                selected_n = float(max_row["selected_n"]) if max_row is not None else float("nan")
                rows.append(
                    {
                        "group_definition": group_definition,
                        "metric": "resource_share_gap",
                        "label": row.get("label", ""),
                        "window": row.get("window", ""),
                        "heldout_module": row.get("heldout_module", ""),
                        "feature_set": row.get("feature_set", ""),
                        "k": row.get("k", float("nan")),
                        "gap": float(row["resource_share_gap"]),
                        "max_group": max_group,
                        "min_group": min_group,
                        "max_group_n": max_n,
                        "min_group_n": min_n,
                        "selected_n": selected_n,
                        "max_group_selected_count": _selected_count(max_row),
                        "min_group_selected_count": _selected_count(min_row),
                        "group_size_safe": bool(pd.notna(max_n) and pd.notna(min_n) and min(max_n, min_n) >= min_group_n),
                        "selected_capacity_safe": bool(pd.notna(selected_n) and selected_n >= min_selected_n),
                    }
                )
        if not standard_gaps.empty and not topk.empty:
            cal = standard_gaps[standard_gaps["metric"] == "calibration_gap"].copy()
            cal = cal.drop_duplicates([key for key in MODEL_SETTING_KEYS if key in cal.columns])
            for _, row in cal.iterrows():
                max_group = row.get("max_group", "")
                min_group = row.get("min_group", "")
                max_row = _topk_group_lookup(topk, row, str(max_group), include_k=False)
                min_row = _topk_group_lookup(topk, row, str(min_group), include_k=False)
                max_n = float(max_row["n"]) if max_row is not None else float("nan")
                min_n = float(min_row["n"]) if min_row is not None else float("nan")
                rows.append(
                    {
                        "group_definition": group_definition,
                        "metric": "standard_calibration_gap_gap",
                        "label": row.get("label", ""),
                        "window": row.get("window", ""),
                        "heldout_module": row.get("heldout_module", ""),
                        "feature_set": row.get("feature_set", ""),
                        "k": float("nan"),
                        "gap": float(row["gap"]),
                        "max_group": max_group,
                        "min_group": min_group,
                        "max_group_n": max_n,
                        "min_group_n": min_n,
                        "selected_n": float("nan"),
                        "max_group_selected_count": float("nan"),
                        "min_group_selected_count": float("nan"),
                        "group_size_safe": bool(pd.notna(max_n) and pd.notna(min_n) and min(max_n, min_n) >= min_group_n),
                        "selected_capacity_safe": True,
                    }
                )
    return pd.DataFrame(rows)


def sample_guardrail_summary_rows(detail: pd.DataFrame) -> pd.DataFrame:
    """Summarize denominator and selected-capacity guardrail pass rates."""
    if detail.empty:
        return pd.DataFrame()
    rows: list[dict[str, Any]] = []
    for (group_definition, metric), part in detail.groupby(["group_definition", "metric"], dropna=False):
        group_safe = part["group_size_safe"].astype(bool)
        selected_safe = part["selected_capacity_safe"].astype(bool)
        rows.append(
            {
                "group_definition": group_definition,
                "metric": metric,
                "n_guardrail_rows": int(len(part)),
                "n_group_size_safe": int(group_safe.sum()),
                "share_group_size_safe": float(group_safe.mean()),
                "n_selected_capacity_safe": int(selected_safe.sum()),
                "share_selected_capacity_safe": float(selected_safe.mean()),
                "min_max_group_n": float(part["max_group_n"].min()),
                "min_min_group_n": float(part["min_group_n"].min()),
                "min_selected_n": float(part["selected_n"].dropna().min()) if part["selected_n"].notna().any() else float("nan"),
            }
        )
    return pd.DataFrame(rows)


def guardrail_strength_rows(uncertainty: pd.DataFrame, sample_summary: pd.DataFrame) -> pd.DataFrame:
    """Rate whether each boundary survives uncertainty and guardrail checks."""
    if uncertainty.empty:
        return pd.DataFrame(
            [
                {
                    "candidate_claim": "guardrail_resource_calibration_boundary",
                    "rating": "Reject",
                    "evidence": "uncertainty_empty",
                    "next_action": "Generate uncertainty rows before using resource/calibration guardrail evidence.",
                }
            ]
        )
    sample_index = (
        sample_summary.set_index(["group_definition", "metric"]) if not sample_summary.empty else pd.DataFrame()
    )
    rows: list[dict[str, str]] = []
    for _, row in uncertainty.iterrows():
        key = (row["group_definition"], row["metric"])
        if not sample_summary.empty and key in sample_index.index:
            sample = sample_index.loc[key]
            group_safe = float(sample["share_group_size_safe"])
            selected_safe = float(sample["share_selected_capacity_safe"])
            sample_evidence = (
                f"group_size_safe={int(sample['n_group_size_safe'])}/{int(sample['n_guardrail_rows'])}; "
                f"selected_capacity_safe={int(sample['n_selected_capacity_safe'])}/{int(sample['n_guardrail_rows'])}"
            )
        else:
            group_safe = 1.0
            selected_safe = 1.0
            sample_evidence = "sample_guardrail_not_applicable"

        mean_ci_low = float(row["mean_gap_ci_low"])
        threshold = float(row["threshold"])
        share_ci_low = float(row["share_ge_threshold_ci_low"])
        if mean_ci_low >= threshold and share_ci_low >= 0.75 and group_safe >= 0.90 and selected_safe >= 0.90:
            rating = "Strong"
        elif (mean_ci_low >= threshold or share_ci_low >= 0.50) and group_safe >= 0.75 and selected_safe >= 0.75:
            rating = "Medium"
        else:
            rating = "Weak"

        rows.append(
            {
                "candidate_claim": f"guardrail_{row['metric']}_{row['group_definition']}",
                "rating": rating,
                "evidence": (
                    f"n_settings={int(row['n_settings'])}; "
                    f"mean_gap={float(row['mean_gap']):.3f}; "
                    f"mean_ci_low={mean_ci_low:.3f}; "
                    f"share_high={float(row['share_ge_threshold']):.3f}; "
                    f"share_ci_low={share_ci_low:.3f}; "
                    f"{sample_evidence}"
                ),
                "next_action": (
                    "If Strong, keep as a surviving deployment-boundary candidate; "
                    "if Medium/Weak, diagnose sample size, capacity, and module-composition explanations before formal reporting."
                ),
            }
        )
    return pd.DataFrame(rows).sort_values("candidate_claim").reset_index(drop=True)


def _read_all(paths: list[str], labels: list[str]) -> dict[str, pd.DataFrame]:
    frames: dict[str, pd.DataFrame] = {}
    for rel in paths:
        group, frame = _read_grouped_frame(ROOT / rel, labels)
        frames[group] = frame
    return frames


def _report_text(
    *,
    mismatch_files: list[str],
    topk_files: list[str],
    standard_gap_files: list[str],
    uncertainty_path: Path,
    detail_path: Path,
    summary_path: Path,
    strength_path: Path,
    strength: pd.DataFrame,
) -> str:
    strong_rows = strength[strength["rating"] == "Strong"] if not strength.empty else pd.DataFrame()
    medium_rows = strength[strength["rating"] == "Medium"] if not strength.empty else pd.DataFrame()
    weak_rows = strength[strength["rating"] == "Weak"] if not strength.empty else pd.DataFrame()
    lines = [
        "# EXP-12 Resource/Calibration Guardrails",
        "",
        "## Purpose",
        "Test whether the surviving resource-share and calibration boundaries remain defensible after setting-level uncertainty checks and sample-size/capacity guardrails.",
        "",
        "## Inputs",
        *[f"- `{path}`" for path in mismatch_files],
        *[f"- `{path}`" for path in topk_files],
        *[f"- `{path}`" for path in standard_gap_files],
        "",
        "## Outputs",
        f"- `{uncertainty_path.relative_to(ROOT)}`",
        f"- `{detail_path.relative_to(ROOT)}`",
        f"- `{summary_path.relative_to(ROOT)}`",
        f"- `{strength_path.relative_to(ROOT)}`",
        "",
        "## Interpretation Rule",
        "This is a setting-level bootstrap over comparable label/window/module/feature/k settings, not a student-level causal interval. Strong requires the mean-gap CI lower bound to clear the practical threshold, the recurring-high-gap share CI lower bound to be at least 0.75, and denominator/capacity guardrails to pass.",
        "",
        "## Key Findings",
    ]
    if strong_rows.empty:
        lines.append("- No resource/calibration boundary reached Strong under these guardrails.")
    else:
        for _, row in strong_rows.iterrows():
            lines.append(f"- `{row['candidate_claim']}` is Strong: {row['evidence']}.")
    if not medium_rows.empty:
        lines.append("")
        lines.append("## Medium Evidence")
        for _, row in medium_rows.iterrows():
            lines.append(f"- `{row['candidate_claim']}` is Medium: {row['evidence']}.")
    if not weak_rows.empty:
        lines.append("")
        lines.append("## Weak Or Boundary Evidence")
        for _, row in weak_rows.iterrows():
            lines.append(f"- `{row['candidate_claim']}` is Weak: {row['evidence']}.")
    lines.extend(
        [
            "",
            "## Next Step",
            "Diagnose whether the strongest resource-share boundaries are mechanically driven by group base rates, selected rates, module composition, or top-k capacity before treating them as a paper-level contribution.",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> None:
    args = parse_args()
    ensure_project_dirs(ROOT)
    tag = args.tag or datetime.now().strftime("%Y%m%d_%H%M%S")
    exp_id = f"exp_12_resource_calibration_guardrails_{tag}"

    mismatch_frames = _read_all(args.mismatch_files, args.labels)
    topk_frames = _read_all(args.topk_files, args.labels)
    standard_gap_frames = _read_all(args.standard_gap_files, args.labels)

    uncertainty = metric_uncertainty_rows(
        mismatch_frames,
        n_bootstrap=args.n_bootstrap,
        seed=args.seed,
        ci=args.ci,
    )
    detail = sample_guardrail_detail_rows(
        mismatch_frames,
        topk_frames,
        standard_gap_frames,
        min_group_n=args.min_group_n,
        min_selected_n=args.min_selected_n,
    )
    sample_summary = sample_guardrail_summary_rows(detail)
    strength = guardrail_strength_rows(uncertainty, sample_summary)

    table_dir = ROOT / "results" / "tables"
    uncertainty_path = table_dir / f"{exp_id}_uncertainty.csv"
    detail_path = table_dir / f"{exp_id}_sample_guardrails.csv"
    sample_summary_path = table_dir / f"{exp_id}_sample_summary.csv"
    strength_path = table_dir / f"{exp_id}_strength.csv"
    write_csv(uncertainty, uncertainty_path)
    write_csv(detail, detail_path)
    write_csv(sample_summary, sample_summary_path)
    write_csv(strength, strength_path)

    report_path = ROOT / "docs" / "experiments" / "exp_12_resource_calibration_guardrails.md"
    report_path.write_text(
        _report_text(
            mismatch_files=args.mismatch_files,
            topk_files=args.topk_files,
            standard_gap_files=args.standard_gap_files,
            uncertainty_path=uncertainty_path,
            detail_path=detail_path,
            summary_path=sample_summary_path,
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
        "resource/calibration guardrail",
        [
            str(uncertainty_path.relative_to(ROOT)),
            str(detail_path.relative_to(ROOT)),
            str(sample_summary_path.relative_to(ROOT)),
            str(strength_path.relative_to(ROOT)),
            str(report_path.relative_to(ROOT)),
        ],
        "Adds setting-level uncertainty and denominator/capacity guardrails for surviving resource-share and calibration boundaries.",
    )

    print(f"Wrote {uncertainty_path.relative_to(ROOT)}")
    print(f"Wrote {detail_path.relative_to(ROOT)}")
    print(f"Wrote {sample_summary_path.relative_to(ROOT)}")
    print(f"Wrote {strength_path.relative_to(ROOT)}")
    print(f"Wrote {report_path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
