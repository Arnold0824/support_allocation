#!/usr/bin/env python3
"""Stress-test simple support-list allocation policies for day-30 LOMO rows."""

from __future__ import annotations

import argparse
import math
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data import ensure_project_dirs, write_csv
from src.features import build_student_course_dataset, label_column, make_feature_sets
from src.models import fit_predict_binary
from src.registry import append_registry
from src.splits import leave_one_module_out_splits


POLICIES = ["group_blind_topk", "group_size_quota", "equal_group_quota", "need_aware_quota"]
GAP_METRICS = ["support_recall", "false_alarm_burden", "resource_share", "selected_rate"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default="OULAD")
    parser.add_argument("--label", default="unsuccessful", choices=["unsuccessful", "withdrawal", "fail_only"])
    parser.add_argument("--model", default="hgb")
    parser.add_argument("--feature-sets", nargs="+", default=["full", "sensitive_removed"])
    parser.add_argument("--windows", nargs="+", type=int, default=[30])
    parser.add_argument("--k-values", nargs="+", type=float, default=[0.05, 0.10, 0.20, 0.30])
    parser.add_argument("--evaluation-group-column", default="highest_education")
    parser.add_argument("--policy-group-column", default="prior_education_bucket")
    parser.add_argument("--policies", nargs="+", default=POLICIES, choices=POLICIES)
    parser.add_argument("--min-group-size", type=int, default=80)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-rows", type=int, default=0)
    parser.add_argument("--tag", default="full_v1")
    return parser.parse_args()


def build_for_window(data_dir: Path, window: int) -> pd.DataFrame:
    assessment_windows = [] if window == 0 else [window]
    return build_student_course_dataset(
        data_dir,
        vle_windows=[window],
        assessment_windows=assessment_windows,
    )


def _quota_counts(groups: pd.Series, selected_n: int, *, policy: str) -> dict[str, int]:
    counts = groups.astype("object").fillna("missing").value_counts().sort_index()
    if counts.empty or selected_n <= 0:
        return {}
    if policy == "group_size_quota":
        raw = counts / counts.sum() * selected_n
    elif policy == "equal_group_quota":
        raw = pd.Series(selected_n / len(counts), index=counts.index)
    else:
        raise KeyError(f"Unknown quota policy: {policy}")
    quotas = np.floor(raw).astype(int)
    remainders = (raw - quotas).sort_values(ascending=False)
    remaining = selected_n - int(quotas.sum())
    for group in remainders.index:
        if remaining <= 0:
            break
        quotas[group] += 1
        remaining -= 1
    quotas = quotas.combine(counts.astype(int), min)
    return {str(group): int(value) for group, value in quotas.items()}


def need_aware_quota_counts(
    train_frame: pd.DataFrame,
    *,
    selected_n: int,
    policy_group_col: str,
    outcome_col: str,
) -> dict[str, int]:
    """Allocate support capacity in proportion to observed training-set group need."""
    if selected_n <= 0 or train_frame.empty:
        return {}
    work = train_frame[[policy_group_col, outcome_col]].copy()
    work[policy_group_col] = work[policy_group_col].astype("object").fillna("missing").astype(str)
    work[outcome_col] = work[outcome_col].astype(int)
    counts = work[policy_group_col].value_counts().sort_index()
    positives = work.groupby(policy_group_col, dropna=False)[outcome_col].sum().reindex(counts.index).fillna(0)
    if float(positives.sum()) > 0:
        raw = positives / float(positives.sum()) * selected_n
    else:
        raw = counts / float(counts.sum()) * selected_n
    quotas = np.floor(raw).astype(int)
    remainders = (raw - quotas).sort_values(ascending=False)
    remaining = selected_n - int(quotas.sum())
    for group in remainders.index:
        if remaining <= 0:
            break
        quotas[group] += 1
        remaining -= 1
    return {str(group): int(value) for group, value in quotas.sort_index().items()}


def policy_selection_mask(
    frame: pd.DataFrame,
    *,
    score_col: str,
    policy: str,
    selected_n: int,
    policy_group_col: str,
    train_frame: pd.DataFrame | None = None,
    outcome_col: str | None = None,
) -> pd.Series:
    """Return selected rows under one support-list allocation policy."""
    if selected_n <= 0 or frame.empty:
        return pd.Series(False, index=frame.index)
    selected_n = min(int(selected_n), len(frame))
    if policy == "group_blind_topk":
        selected_idx = frame.nlargest(selected_n, score_col).index
        return frame.index.to_series().isin(selected_idx)
    if policy == "need_aware_quota":
        if train_frame is None or outcome_col is None:
            raise ValueError("need_aware_quota requires train_frame and outcome_col")
        quotas = need_aware_quota_counts(
            train_frame,
            selected_n=selected_n,
            policy_group_col=policy_group_col,
            outcome_col=outcome_col,
        )
    elif policy in {"group_size_quota", "equal_group_quota"}:
        quotas = _quota_counts(frame[policy_group_col], selected_n, policy=policy)
    else:
        raise KeyError(f"Unknown policy: {policy}")
    selected: set[Any] = set()
    for group, quota in quotas.items():
        if quota <= 0:
            continue
        part = frame[frame[policy_group_col].astype("object").fillna("missing").astype(str) == group]
        selected.update(part.nlargest(quota, score_col).index.tolist())
    if len(selected) < selected_n:
        remaining = frame.loc[~frame.index.isin(selected)]
        selected.update(remaining.nlargest(selected_n - len(selected), score_col).index.tolist())
    if len(selected) > selected_n:
        selected = set(frame.loc[list(selected)].nlargest(selected_n, score_col).index.tolist())
    return frame.index.to_series().isin(selected)


def _gap(values: pd.Series, groups: pd.Series) -> tuple[float, str, str]:
    values = values.dropna()
    if values.empty:
        return float("nan"), "", ""
    return float(values.max() - values.min()), str(groups.loc[values.idxmax()]), str(groups.loc[values.idxmin()])


def policy_metric_summary(
    frame: pd.DataFrame,
    selected: pd.Series,
    *,
    outcome_col: str,
    evaluation_group_col: str,
    min_group_size: int,
) -> dict[str, Any]:
    """Summarize total and group-level intervention consequences for one policy."""
    work = frame[[outcome_col, evaluation_group_col]].copy()
    work[outcome_col] = work[outcome_col].astype(int)
    work[evaluation_group_col] = work[evaluation_group_col].astype("object").fillna("missing")
    work["selected"] = pd.Series(selected, index=frame.index).astype(bool).to_numpy()
    positives = work[outcome_col] == 1
    negatives = work[outcome_col] == 0
    selected_mask = work["selected"]
    benefit = int((selected_mask & positives).sum())
    burden = int((selected_mask & negatives).sum())
    selected_n = int(selected_mask.sum())
    rows: list[dict[str, Any]] = []
    for group, part in work.groupby(evaluation_group_col, dropna=False):
        if len(part) < min_group_size:
            continue
        part_selected = part["selected"]
        part_positive = part[outcome_col] == 1
        part_negative = part[outcome_col] == 0
        rows.append(
            {
                "group": str(group),
                "support_recall": float((part_selected & part_positive).sum() / part_positive.sum())
                if part_positive.sum()
                else float("nan"),
                "false_alarm_burden": float((part_selected & part_negative).sum() / part_negative.sum())
                if part_negative.sum()
                else float("nan"),
                "resource_share": float(part_selected.sum() / selected_n) if selected_n else float("nan"),
                "selected_rate": float(part_selected.mean()) if len(part) else float("nan"),
            }
        )
    group_metrics = pd.DataFrame(rows)
    out: dict[str, Any] = {
        "selected_n": selected_n,
        "total_support_recall": float(benefit / positives.sum()) if positives.sum() else float("nan"),
        "total_false_alarm_burden": float(burden / negatives.sum()) if negatives.sum() else float("nan"),
        "total_benefit_count": float(benefit),
        "total_burden_count": float(burden),
        "benefit_to_burden_ratio": float(benefit / burden) if burden else float("inf"),
    }
    if group_metrics.empty:
        for metric in GAP_METRICS:
            out[f"{metric}_gap"] = float("nan")
            out[f"{metric}_max_group"] = ""
            out[f"{metric}_min_group"] = ""
        return out
    groups = group_metrics["group"]
    for metric in GAP_METRICS:
        gap, max_group, min_group = _gap(group_metrics[metric], groups)
        out[f"{metric}_gap"] = gap
        out[f"{metric}_max_group"] = max_group
        out[f"{metric}_min_group"] = min_group
    return out


def _safe_delta(value: float, baseline: float) -> float:
    if pd.isna(value) or pd.isna(baseline):
        return float("nan")
    if math.isinf(float(value)) and math.isinf(float(baseline)):
        return float("nan")
    return float(value - baseline)


def policy_delta_rows(results: pd.DataFrame) -> pd.DataFrame:
    """Compare each policy to group-blind top-k for the same deployment setting."""
    if results.empty:
        return pd.DataFrame()
    group_cols = [
        col
        for col in ["window", "heldout_module", "label", "model", "feature_set", "evaluation_group_column", "policy_group_column", "k"]
        if col in results.columns
    ]
    rows: list[dict[str, Any]] = []
    for keys, part in results.groupby(group_cols, dropna=False):
        if not isinstance(keys, tuple):
            keys = (keys,)
        base_rows = part[part["policy"] == "group_blind_topk"]
        if base_rows.empty:
            continue
        base = base_rows.iloc[0]
        for _, row in part[part["policy"] != "group_blind_topk"].iterrows():
            out = {col: value for col, value in zip(group_cols, keys)}
            out["policy"] = row["policy"]
            for metric in [
                "support_recall_gap",
                "false_alarm_burden_gap",
                "resource_share_gap",
                "selected_rate_gap",
                "total_support_recall",
                "total_false_alarm_burden",
                "benefit_to_burden_ratio",
            ]:
                out[f"{metric}_delta"] = _safe_delta(row[metric], base[metric])
            out["support_gap_improved"] = bool(out["support_recall_gap_delta"] <= -0.05)
            out["overall_support_recall_cost_gt_02"] = bool(out["total_support_recall_delta"] < -0.02)
            out["false_alarm_gap_worse_gt_02"] = bool(out["false_alarm_burden_gap_delta"] > 0.02)
            if out["support_gap_improved"] and not out["overall_support_recall_cost_gt_02"] and not out["false_alarm_gap_worse_gt_02"]:
                out["tradeoff_type"] = "gap_improved_without_major_cost"
            elif out["support_gap_improved"]:
                out["tradeoff_type"] = "gap_improved_with_tradeoff"
            else:
                out["tradeoff_type"] = "no_gap_improvement"
            rows.append(out)
    return pd.DataFrame(rows)


def policy_strength_rows(deltas: pd.DataFrame) -> pd.DataFrame:
    if deltas.empty:
        return pd.DataFrame(
            [
                {
                    "candidate_claim": "policy_allocation_tradeoff",
                    "rating": "Reject",
                    "evidence": "deltas_empty",
                    "next_action": "Regenerate policy stress test before using policy evidence.",
                }
            ]
        )
    improved = deltas[deltas["support_gap_improved"] == True]
    clean = deltas[deltas["tradeoff_type"] == "gap_improved_without_major_cost"]
    tradeoff = deltas[deltas["tradeoff_type"] == "gap_improved_with_tradeoff"]
    rows = [
        {
            "candidate_claim": "policy_can_reduce_support_gap",
            "rating": "Strong" if len(improved) / len(deltas) >= 0.50 else "Medium" if len(improved) / len(deltas) >= 0.25 else "Weak",
            "evidence": f"support_gap_improved={len(improved)}/{len(deltas)}",
            "next_action": "Inspect tradeoffs before treating policy improvement as a contribution.",
        },
        {
            "candidate_claim": "policy_gap_reduction_without_major_cost",
            "rating": "Strong" if len(clean) / len(deltas) >= 0.50 else "Medium" if len(clean) / len(deltas) >= 0.25 else "Weak",
            "evidence": f"clean_gap_improvement={len(clean)}/{len(deltas)}",
            "next_action": "Only this row can support a practical intervention-policy contribution.",
        },
        {
            "candidate_claim": "policy_tradeoff_boundary",
            "rating": "Strong" if len(tradeoff) / len(deltas) >= 0.33 else "Medium" if len(tradeoff) else "Weak",
            "evidence": f"gap_improved_with_tradeoff={len(tradeoff)}/{len(deltas)}",
            "next_action": "If tradeoffs are common, frame policy simulation as boundary evidence rather than a fix.",
        },
    ]
    return pd.DataFrame(rows)


def run_rows_for_split(
    train: pd.DataFrame,
    test: pd.DataFrame,
    *,
    y_score: np.ndarray,
    label_col: str,
    label: str,
    model_name: str,
    feature_set: str,
    heldout_module: str,
    window: int,
    k_values: list[float],
    policies: list[str],
    evaluation_group_col: str,
    policy_group_col: str,
    min_group_size: int,
) -> list[dict[str, Any]]:
    pred = test.copy()
    pred["risk_score"] = y_score
    pred["y_true"] = pred[label_col].astype(int)
    rows: list[dict[str, Any]] = []
    for k in k_values:
        selected_n = max(1, int(math.ceil(len(pred) * k)))
        for policy in policies:
            selected = policy_selection_mask(
                pred,
                score_col="risk_score",
                policy=policy,
                selected_n=selected_n,
                policy_group_col=policy_group_col,
                train_frame=train,
                outcome_col=label_col,
            )
            row: dict[str, Any] = {
                "window": int(window),
                "heldout_module": heldout_module,
                "label": label,
                "model": model_name,
                "feature_set": feature_set,
                "policy": policy,
                "evaluation_group_column": evaluation_group_col,
                "policy_group_column": policy_group_col,
                "k": float(k),
                "test_rows": int(len(pred)),
            }
            row.update(
                policy_metric_summary(
                    pred,
                    selected,
                    outcome_col="y_true",
                    evaluation_group_col=evaluation_group_col,
                    min_group_size=min_group_size,
                )
            )
            rows.append(row)
    return rows


def markdown_table(df: pd.DataFrame) -> str:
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


def main() -> None:
    args = parse_args()
    ensure_project_dirs(ROOT)
    tag = args.tag or datetime.now().strftime("%Y%m%d_%H%M%S")
    exp_id = f"exp_10_policy_allocation_{tag}_d{'_'.join(str(w) for w in args.windows)}"
    label_col = label_column(args.label)

    result_rows: list[dict[str, Any]] = []
    for window in args.windows:
        df = build_for_window(ROOT / args.data_dir, window)
        if args.max_rows and args.max_rows < len(df):
            df = df.sample(args.max_rows, random_state=args.seed).reset_index(drop=True)
        feature_sets = make_feature_sets(df)
        for heldout_module, train_idx, test_idx in leave_one_module_out_splits(df):
            train = df.loc[train_idx].copy()
            test = df.loc[test_idx].copy()
            for feature_set in args.feature_sets:
                _model, y_score, _y_pred, _threshold = fit_predict_binary(
                    train,
                    test,
                    feature_sets[feature_set],
                    label_col,
                    model_name=args.model,
                    seed=args.seed,
                )
                result_rows.extend(
                    run_rows_for_split(
                        train,
                        test,
                        y_score=y_score,
                        label_col=label_col,
                        label=args.label,
                        model_name=args.model,
                        feature_set=feature_set,
                        heldout_module=heldout_module,
                        window=window,
                        k_values=args.k_values,
                        policies=args.policies,
                        evaluation_group_col=args.evaluation_group_column,
                        policy_group_col=args.policy_group_column,
                        min_group_size=args.min_group_size,
                    )
                )

    results = pd.DataFrame(result_rows)
    deltas = policy_delta_rows(results)
    strength = policy_strength_rows(deltas)

    results_path = ROOT / "results" / "tables" / f"{exp_id}_results.csv"
    deltas_path = ROOT / "results" / "tables" / f"{exp_id}_deltas.csv"
    strength_path = ROOT / "results" / "tables" / f"{exp_id}_strength.csv"
    report_path = ROOT / "docs" / "experiments" / "exp_10_policy_allocation.md"
    strength_md_path = ROOT / "docs" / "evidence" / "experimental_strength_matrix.md"

    write_csv(results, results_path)
    write_csv(deltas, deltas_path)
    write_csv(strength, strength_path)

    report_path.write_text(
        "\n".join(
            [
                "# EXP-10 Policy Allocation Stress Test",
                "",
                "## Purpose",
                "Test whether simple support-list allocation policies reduce day-30 support-recall gaps without shifting burden or sacrificing overall support recall.",
                "",
                "## Configuration",
                f"- Label: `{args.label}`",
                f"- Model: `{args.model}`",
                f"- Feature sets: `{', '.join(args.feature_sets)}`",
                f"- Windows: `{args.windows}`",
                f"- k values: `{args.k_values}`",
                f"- Evaluation group: `{args.evaluation_group_column}`",
                f"- Policy group: `{args.policy_group_column}`",
                f"- Policies: `{', '.join(args.policies)}`",
                f"- Minimum group size: `{args.min_group_size}`",
                "",
                "## Outputs",
                f"- `{results_path.relative_to(ROOT)}`",
                f"- `{deltas_path.relative_to(ROOT)}`",
                f"- `{strength_path.relative_to(ROOT)}`",
                "",
                "## Strength",
                markdown_table(strength),
                "",
                "## Interpretation Rule",
                "- A policy is not a fix if it reduces support-recall gap by moving burden to another group or lowering total support recall.",
                "- These policies are simple stress tests, not final deployment recommendations.",
                "- If clean gap improvement is weak, keep deployment-boundary fairness as the stronger contribution candidate.",
                "",
            ]
        ),
        encoding="utf-8",
    )

    existing_strength = strength_md_path.read_text(encoding="utf-8") if strength_md_path.exists() else "# Experimental Strength Matrix\n"
    if "## Latest module-diagnostics audit Policy Allocation Stress Test" in existing_strength:
        existing_strength = existing_strength.split("## Latest module-diagnostics audit Policy Allocation Stress Test")[0].rstrip() + "\n"
    strength_md_path.write_text(
        existing_strength
        + "\n## Latest module-diagnostics audit Policy Allocation Stress Test\n"
        + markdown_table(strength)
        + "\n\n## Policy Decision\n"
        + "Use policy-allocation evidence only after checking total support recall and false-alarm burden tradeoffs. Do not claim a policy fix from support-gap reduction alone.\n",
        encoding="utf-8",
    )

    clean_row = strength[strength["candidate_claim"] == "policy_gap_reduction_without_major_cost"]
    signal = "policy boundary"
    if not clean_row.empty and clean_row.iloc[0]["rating"] in {"Strong", "Medium"}:
        signal = "policy candidate"
    append_registry(
        ROOT / "docs" / "experiments" / "experiment_registry.md",
        exp_id,
        "module-diagnostics audit",
        "complete",
        signal,
        [
            str(results_path.relative_to(ROOT)),
            str(deltas_path.relative_to(ROOT)),
            str(strength_path.relative_to(ROOT)),
            str(report_path.relative_to(ROOT)),
            str(strength_md_path.relative_to(ROOT)),
        ],
        "Policy allocation stress test compares group-blind top-k with simple quota policies and records tradeoffs.",
    )
    print(f"Wrote {results_path.relative_to(ROOT)}")
    print(f"Wrote {deltas_path.relative_to(ROOT)}")
    print(f"Wrote {strength_path.relative_to(ROOT)}")
    print(f"Wrote {report_path.relative_to(ROOT)}")
    print(f"Wrote {strength_md_path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
