#!/usr/bin/env python3
"""Bootstrap confidence intervals for main top-k intervention gaps."""

from __future__ import annotations

import argparse
from datetime import datetime
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data import ensure_project_dirs, write_csv
from src.registry import append_registry
from src.simulation import topk_intervention_metrics


METRICS = ["support_recall", "false_alarm_burden", "resource_share", "selected_rate"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-tag", default="full_v2")
    parser.add_argument("--label", default="unsuccessful")
    parser.add_argument("--split", default="student_group")
    parser.add_argument("--model", default="hgb")
    parser.add_argument("--feature-sets", nargs="+", default=["full", "sensitive_removed", "behavior_only"])
    parser.add_argument("--group-columns", nargs="+", default=["highest_education"])
    parser.add_argument("--k-values", nargs="+", type=float, default=[0.05, 0.10, 0.20, 0.30])
    parser.add_argument("--min-group-size", type=int, default=80)
    parser.add_argument("--n-bootstrap", type=int, default=1000)
    parser.add_argument("--ci", type=float, default=0.95)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--tag", default=None)
    return parser.parse_args()


def prediction_path(args: argparse.Namespace, feature_set: str) -> Path:
    filename = (
        f"exp_03_baseline_fairness_{args.baseline_tag}_{args.label}_{args.split}_"
        f"{feature_set}_{args.model}_predictions.csv"
    )
    return ROOT / "results" / "runs" / filename


def eligible_groups(pred: pd.DataFrame, group_col: str, min_group_size: int) -> list[str]:
    groups = pred[group_col].astype("object").fillna("missing")
    counts = groups.value_counts()
    return [str(group) for group, count in counts.items() if int(count) >= min_group_size]


def gap_rows(metrics: pd.DataFrame, metadata: dict, eligible: set[str]) -> list[dict]:
    rows = []
    if metrics.empty:
        return rows
    metrics = metrics[metrics["group"].isin(eligible)].copy()
    if metrics.empty:
        return rows
    for k, part in metrics.groupby("k"):
        for metric in METRICS:
            values = part[metric].replace([np.inf, -np.inf], np.nan).dropna()
            if len(values) < 2:
                continue
            max_idx = values.idxmax()
            min_idx = values.idxmin()
            rows.append(
                {
                    **metadata,
                    "k": float(k),
                    "metric": metric,
                    "gap": float(values.loc[max_idx] - values.loc[min_idx]),
                    "max_group": str(part.loc[max_idx, "group"]),
                    "min_group": str(part.loc[min_idx, "group"]),
                    "eligible_group_count": int(len(eligible)),
                }
            )
    return rows


def metric_gaps(
    pred: pd.DataFrame,
    group_col: str,
    k_values: list[float],
    min_group_size: int,
    metadata: dict,
    use_original_guardrail: bool,
    fixed_eligible: set[str] | None = None,
) -> list[dict]:
    eligible = fixed_eligible or set(eligible_groups(pred, group_col, min_group_size))
    if len(eligible) < 2:
        return []
    metrics = topk_intervention_metrics(
        pred.reset_index(drop=True),
        score_col="risk_score",
        outcome_col="y_true",
        group_col=group_col,
        k_values=k_values,
        min_group_size=min_group_size if use_original_guardrail else 1,
    )
    return gap_rows(metrics, metadata, eligible)


def evidence_band(observed_gap: float, ci_low: float) -> str:
    if ci_low >= 0.15:
        return "strong"
    if ci_low >= 0.10:
        return "medium"
    if ci_low >= 0.05:
        return "weak"
    if observed_gap >= 0.10:
        return "uncertain"
    return "none"


def summarize_bootstrap(observed: pd.DataFrame, samples: pd.DataFrame, ci: float) -> pd.DataFrame:
    if observed.empty or samples.empty:
        return pd.DataFrame()
    alpha = 1.0 - ci
    lower_q = alpha / 2.0
    upper_q = 1.0 - alpha / 2.0
    key_cols = ["label", "split", "model", "feature_set", "group_column", "k", "metric"]
    rows = []
    for keys, obs_part in observed.groupby(key_cols):
        sample_part = samples
        for col, value in zip(key_cols, keys):
            sample_part = sample_part[sample_part[col] == value]
        if sample_part.empty:
            continue
        gaps = sample_part["gap"].to_numpy()
        max_group_mode = sample_part["max_group"].mode()
        min_group_mode = sample_part["min_group"].mode()
        observed_row = obs_part.iloc[0]
        ci_low = float(np.quantile(gaps, lower_q))
        ci_high = float(np.quantile(gaps, upper_q))
        rows.append(
            {
                **{col: value for col, value in zip(key_cols, keys)},
                "observed_gap": float(observed_row["gap"]),
                "ci_low": ci_low,
                "ci_high": ci_high,
                "boot_mean": float(np.mean(gaps)),
                "boot_sd": float(np.std(gaps, ddof=1)) if len(gaps) > 1 else float("nan"),
                "n_bootstrap": int(len(gaps)),
                "ci_level": float(ci),
                "observed_max_group": str(observed_row["max_group"]),
                "observed_min_group": str(observed_row["min_group"]),
                "bootstrap_max_group_mode": str(max_group_mode.iloc[0]) if not max_group_mode.empty else "",
                "bootstrap_min_group_mode": str(min_group_mode.iloc[0]) if not min_group_mode.empty else "",
                "practical_10pp_supported": bool(ci_low >= 0.10),
                "evidence_band": evidence_band(float(observed_row["gap"]), ci_low),
                "eligible_group_count": int(observed_row["eligible_group_count"]),
            }
        )
    return pd.DataFrame(rows).sort_values(key_cols).reset_index(drop=True)


def contribution_signal(summary: pd.DataFrame) -> str:
    if summary.empty:
        return "none"
    bands = set(summary["evidence_band"].dropna().astype(str))
    if "strong" in bands:
        return "strong"
    if "medium" in bands:
        return "medium"
    if "weak" in bands:
        return "weak"
    if "uncertain" in bands:
        return "uncertain"
    return "none"


def main() -> None:
    args = parse_args()
    ensure_project_dirs(ROOT)
    tag = args.tag or datetime.now().strftime("%Y%m%d_%H%M%S")
    exp_id = f"exp_08_topk_bootstrap_{tag}"
    rng = np.random.default_rng(args.seed)

    observed_rows = []
    sample_rows = []
    for feature_set in args.feature_sets:
        path = prediction_path(args, feature_set)
        if not path.exists():
            raise FileNotFoundError(f"Missing prediction file: {path}")
        pred = pd.read_csv(path)
        metadata_base = {
            "label": args.label,
            "split": args.split,
            "model": args.model,
            "feature_set": feature_set,
            "prediction_file": str(path.relative_to(ROOT)),
        }
        for group_col in args.group_columns:
            metadata = {**metadata_base, "group_column": group_col}
            fixed_eligible = set(eligible_groups(pred, group_col, args.min_group_size))
            observed_rows.extend(
                metric_gaps(
                    pred,
                    group_col,
                    args.k_values,
                    args.min_group_size,
                    metadata,
                    use_original_guardrail=True,
                    fixed_eligible=fixed_eligible,
                )
            )
            for boot_id in range(args.n_bootstrap):
                sample_idx = rng.integers(0, len(pred), size=len(pred))
                sample = pred.iloc[sample_idx].reset_index(drop=True)
                boot_metadata = {**metadata, "bootstrap_id": boot_id}
                sample_rows.extend(
                    metric_gaps(
                        sample,
                        group_col,
                        args.k_values,
                        args.min_group_size,
                        boot_metadata,
                        use_original_guardrail=False,
                        fixed_eligible=fixed_eligible,
                    )
                )

    observed = pd.DataFrame(observed_rows)
    samples = pd.DataFrame(sample_rows)
    summary = summarize_bootstrap(observed, samples, args.ci)

    observed_path = ROOT / "results" / "tables" / f"{exp_id}_observed.csv"
    samples_path = ROOT / "results" / "tables" / f"{exp_id}_samples.csv"
    summary_path = ROOT / "results" / "tables" / f"{exp_id}_ci.csv"
    write_csv(observed, observed_path)
    write_csv(samples, samples_path)
    write_csv(summary, summary_path)

    report_path = ROOT / "docs" / "experiments" / "exp_08_topk_bootstrap.md"
    report_path.write_text(
        f"""# EXP-08 Top-k Bootstrap Intervals

## Purpose
Add uncertainty intervals to the main intervention-facing top-k gaps so the paper does not rely on point estimates only.

## Configuration
- Baseline prediction tag: `{args.baseline_tag}`
- Label: `{args.label}`
- Split: `{args.split}`
- Model: `{args.model}`
- Feature sets: `{', '.join(args.feature_sets)}`
- Group columns: `{', '.join(args.group_columns)}`
- k values: `{args.k_values}`
- Bootstrap samples: `{args.n_bootstrap}`
- CI level: `{args.ci}`

## Outputs
- `{observed_path.relative_to(ROOT)}`
- `{samples_path.relative_to(ROOT)}`
- `{summary_path.relative_to(ROOT)}`

## Interpretation Rule
Use the lower confidence bound, not only the observed gap. A support-recall gap is a stronger paper claim when the lower bound is at least 10 percentage points.
""",
        encoding="utf-8",
    )

    append_registry(
        ROOT / "docs" / "experiments" / "experiment_registry.md",
        exp_id,
        "deployment-boundary audit",
        "complete",
        contribution_signal(summary),
        [
            str(summary_path.relative_to(ROOT)),
            str(report_path.relative_to(ROOT)),
        ],
        "Bootstrap confidence intervals generated for main top-k intervention gaps.",
    )


if __name__ == "__main__":
    main()
