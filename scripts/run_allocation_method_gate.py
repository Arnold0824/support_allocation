#!/usr/bin/env python3
"""Run a literature-informed allocation method gate for allocation-method screen."""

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
from src.features import build_student_course_dataset, label_column, make_feature_sets
from src.models import fit_predict_binary
from src.registry import append_registry
from src.splits import leave_one_module_out_splits
from scripts.run_policy_allocation_stress_test import markdown_table, policy_delta_rows, run_rows_for_split
from scripts.summarize_resource_feature_policy_gate import policy_repair_summary_rows


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default="OULAD")
    parser.add_argument("--labels", nargs="+", default=["unsuccessful", "withdrawal"])
    parser.add_argument("--model", default="hgb")
    parser.add_argument(
        "--feature-sets",
        nargs="+",
        default=["full", "sensitive_removed", "proxy_controlled", "behavior_only"],
    )
    parser.add_argument("--windows", nargs="+", type=int, default=[30, 60])
    parser.add_argument("--k-values", nargs="+", type=float, default=[0.05, 0.10, 0.20, 0.30])
    parser.add_argument("--evaluation-group-column", default="education_safe_group")
    parser.add_argument("--policy-group-column", default="education_safe_group")
    parser.add_argument(
        "--policies",
        nargs="+",
        default=["group_blind_topk", "group_size_quota", "equal_group_quota", "need_aware_quota"],
        choices=["group_blind_topk", "group_size_quota", "equal_group_quota", "need_aware_quota"],
    )
    parser.add_argument("--min-group-size", type=int, default=80)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-rows", type=int, default=0)
    parser.add_argument("--tag", default=None)
    return parser.parse_args()


def build_for_window(data_dir: Path, window: int) -> pd.DataFrame:
    assessment_windows = [] if window == 0 else [window]
    return build_student_course_dataset(
        data_dir,
        vle_windows=[window],
        assessment_windows=assessment_windows,
    )


def _rating_repair(clean_share: float, tradeoff_share: float) -> str:
    if clean_share >= 0.50 and tradeoff_share < 0.33:
        return "Strong"
    if clean_share >= 0.25:
        return "Medium"
    if clean_share > 0:
        return "Weak"
    return "Reject"


def _rating_tradeoff(tradeoff_share: float) -> str:
    if tradeoff_share >= 0.33:
        return "Strong"
    if tradeoff_share > 0:
        return "Medium"
    return "Weak"


def method_gate_strength_rows(policy_summary: pd.DataFrame) -> pd.DataFrame:
    """Rate whether the need-aware policy is a clean method candidate."""
    if policy_summary.empty or "need_aware_quota" not in set(policy_summary["policy"].astype(str)):
        return pd.DataFrame(
            [
                {
                    "candidate_claim": "need_aware_policy_repairs_resource_allocation_boundary",
                    "rating": "Reject",
                    "evidence": "need_aware_quota_missing",
                    "next_action": "Run allocation-method screen with need_aware_quota before considering a method contribution.",
                }
            ]
        )
    policy_summary = policy_summary.copy()
    if "clean_resource_improvement_share" not in policy_summary.columns:
        policy_summary["clean_resource_improvement_share"] = (
            policy_summary["clean_resource_gap_improved"] / policy_summary["n_policy_settings"].replace(0, pd.NA)
        ).fillna(0.0)
    if "mean_total_support_recall_delta" not in policy_summary.columns:
        policy_summary["mean_total_support_recall_delta"] = 0.0
    row = policy_summary[policy_summary["policy"] == "need_aware_quota"].iloc[0]
    total = int(row["n_policy_settings"])
    clean = int(row["clean_resource_gap_improved"])
    support_tradeoffs = int(row["support_tradeoff_rows"])
    false_alarm_tradeoffs = int(row["false_alarm_tradeoff_rows"])
    tradeoffs = support_tradeoffs + false_alarm_tradeoffs
    clean_share = clean / total if total else 0.0
    tradeoff_share = tradeoffs / total if total else 0.0
    evidence = (
        f"clean_resource_gap_improved={clean}/{total}; "
        f"support_tradeoffs={support_tradeoffs}; false_alarm_tradeoffs={false_alarm_tradeoffs}; "
        f"clean_share={clean_share:.3f}; tradeoff_share={tradeoff_share:.3f}"
    )
    best_policy = policy_summary.sort_values(
        ["clean_resource_improvement_share", "mean_total_support_recall_delta"],
        ascending=[False, False],
    ).iloc[0]
    return pd.DataFrame(
        [
            {
                "candidate_claim": "need_aware_policy_repairs_resource_allocation_boundary",
                "rating": _rating_repair(clean_share, tradeoff_share),
                "evidence": evidence,
                "next_action": "Only use as method contribution if clean improvement is broad and tradeoffs stay low.",
            },
            {
                "candidate_claim": "need_aware_policy_tradeoff_boundary",
                "rating": _rating_tradeoff(tradeoff_share),
                "evidence": evidence,
                "next_action": "If Medium/Strong, frame need-aware allocation as a tradeoff diagnostic rather than a repair.",
            },
            {
                "candidate_claim": "allocation_method_best_clean_policy",
                "rating": "Medium" if str(best_policy["policy"]) == "need_aware_quota" else "Weak",
                "evidence": (
                    f"best_policy={best_policy['policy']}; "
                    f"clean_resource_improvement_share={float(best_policy['clean_resource_improvement_share']):.3f}; "
                    f"mean_total_support_recall_delta={float(best_policy['mean_total_support_recall_delta']):.3f}"
                ),
                "next_action": "Use to decide whether to expand method search or downgrade repair claims.",
            },
        ]
    )


def _report_text(
    *,
    args: argparse.Namespace,
    results_path: Path,
    deltas_path: Path,
    policy_summary_path: Path,
    strength_path: Path,
    policy_summary: pd.DataFrame,
    strength: pd.DataFrame,
) -> str:
    return "\n".join(
        [
            "# EXP-14 Method Literature Tests",
            "",
            "## Purpose",
            "Test whether a literature-informed need-aware top-k allocation policy can reduce the resource/benefit allocation boundary without unacceptable support-recall or false-alarm tradeoffs.",
            "",
            "## Configuration",
            f"- Labels: `{', '.join(args.labels)}`",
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
            f"- `{policy_summary_path.relative_to(ROOT)}`",
            f"- `{strength_path.relative_to(ROOT)}`",
            "",
            "## Policy Summary",
            markdown_table(policy_summary),
            "",
            "## Strength",
            markdown_table(strength),
            "",
            "## Interpretation Rule",
            "- The need-aware policy uses training-set group outcome prevalence to allocate limited top-k capacity across policy groups, then ranks within each group by predicted risk.",
            "- It is a method gate, not a deployment recommendation.",
            "- A policy is not a repair if it reduces resource-share gaps by lowering total support recall or worsening false-alarm burden gaps.",
            "",
        ]
    )


def main() -> None:
    args = parse_args()
    ensure_project_dirs(ROOT)
    tag = args.tag or datetime.now().strftime("%Y%m%d_%H%M%S")
    exp_id = f"exp_14_allocation_method_gate_{tag}"

    result_rows: list[dict[str, Any]] = []
    for window in args.windows:
        df = build_for_window(ROOT / args.data_dir, window)
        if args.max_rows and args.max_rows < len(df):
            df = df.sample(args.max_rows, random_state=args.seed).reset_index(drop=True)
        feature_sets = make_feature_sets(df)
        splits = list(leave_one_module_out_splits(df))
        for label in args.labels:
            label_col = label_column(label)
            for heldout_module, train_idx, test_idx in splits:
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
                            label=label,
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
    policy_summary = policy_repair_summary_rows(deltas)
    strength = method_gate_strength_rows(policy_summary)

    results_path = ROOT / "results" / "tables" / f"{exp_id}_results.csv"
    deltas_path = ROOT / "results" / "tables" / f"{exp_id}_deltas.csv"
    policy_summary_path = ROOT / "results" / "tables" / f"{exp_id}_policy_summary.csv"
    strength_path = ROOT / "results" / "tables" / f"{exp_id}_strength.csv"
    report_path = ROOT / "docs" / "experiments" / "exp_14_method_literature_tests.md"

    write_csv(results, results_path)
    write_csv(deltas, deltas_path)
    write_csv(policy_summary, policy_summary_path)
    write_csv(strength, strength_path)
    report_path.write_text(
        _report_text(
            args=args,
            results_path=results_path,
            deltas_path=deltas_path,
            policy_summary_path=policy_summary_path,
            strength_path=strength_path,
            policy_summary=policy_summary,
            strength=strength,
        ),
        encoding="utf-8",
    )

    signal = "method gate boundary"
    repair_rows = strength[strength["candidate_claim"] == "need_aware_policy_repairs_resource_allocation_boundary"]
    if not repair_rows.empty and repair_rows.iloc[0]["rating"] == "Strong":
        signal = "method repair candidate"
    append_registry(
        ROOT / "docs" / "experiments" / "experiment_registry.md",
        exp_id,
        "allocation-method screen",
        "complete",
        signal,
        [
            str(results_path.relative_to(ROOT)),
            str(deltas_path.relative_to(ROOT)),
            str(policy_summary_path.relative_to(ROOT)),
            str(strength_path.relative_to(ROOT)),
            str(report_path.relative_to(ROOT)),
        ],
        "Tests whether a need-aware top-k allocation method improves resource allocation without support or burden tradeoffs.",
    )
    print(f"Wrote {results_path.relative_to(ROOT)}")
    print(f"Wrote {deltas_path.relative_to(ROOT)}")
    print(f"Wrote {policy_summary_path.relative_to(ROOT)}")
    print(f"Wrote {strength_path.relative_to(ROOT)}")
    print(f"Wrote {report_path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
