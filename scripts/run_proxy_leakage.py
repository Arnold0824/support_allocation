#!/usr/bin/env python3
"""Run proxy-leakage audit proxy leakage diagnostics."""

from __future__ import annotations

import argparse
from datetime import datetime
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data import ensure_project_dirs, write_csv
from src.features import build_student_course_dataset, make_feature_sets, proxy_targets
from src.metrics import binary_classification_metrics
from src.models import fit_predict_binary
from src.plots import save_barplot
from src.registry import append_registry
from src.splits import student_group_split


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default="OULAD")
    parser.add_argument("--model", default="hgb")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-rows", type=int, default=0)
    parser.add_argument("--tag", default=None)
    return parser.parse_args()


def contribution_band(auc: float) -> str:
    leakage = auc - 0.5
    if auc >= 0.70:
        return "strong"
    if auc >= 0.60:
        return "medium"
    if auc >= 0.55:
        return "weak"
    return "none"


def strongest_band(bands: pd.Series) -> str:
    order = {"none": 0, "weak": 1, "medium": 2, "strong": 3}
    if bands.empty:
        return "none"
    return max((str(b) for b in bands), key=lambda band: order.get(band, -1))


def main() -> None:
    args = parse_args()
    ensure_project_dirs(ROOT)
    tag = args.tag or datetime.now().strftime("%Y%m%d_%H%M%S")
    exp_id = f"exp_05_proxy_leakage_{tag}"
    df = build_student_course_dataset(ROOT / args.data_dir)
    if args.max_rows and args.max_rows < len(df):
        df = df.sample(args.max_rows, random_state=args.seed).reset_index(drop=True)
    feature_sets = make_feature_sets(df)
    rows = []
    target_to_columns = {
        "disability_Y": ["disability"],
        "imd_low_0_30_vs_high_70_100": ["imd_band"],
        "prior_education_low": ["highest_education"],
        "age_35plus": ["age_band"],
    }
    for target_name, target in proxy_targets(df).items():
        work = df.copy()
        work["_proxy_target"] = target
        work = work[work["_proxy_target"].notna()].copy()
        work["_proxy_target"] = work["_proxy_target"].astype(int)
        train_idx, test_idx = student_group_split(work, seed=args.seed)
        train = work.loc[train_idx].copy()
        test = work.loc[test_idx].copy()
        candidates = {
            "behavior_only": feature_sets["behavior_only"],
            "behavior_plus_registration": feature_sets["behavior_plus_registration"],
            "all_except_target": [c for c in feature_sets["full"] if c not in target_to_columns[target_name]],
        }
        for feature_set, features in candidates.items():
            model, y_score, y_pred, threshold = fit_predict_binary(
                train,
                test,
                features,
                "_proxy_target",
                model_name=args.model,
                seed=args.seed,
            )
            metrics = binary_classification_metrics(test["_proxy_target"].to_numpy(), y_score, y_pred)
            rows.append(
                {
                    "target": target_name,
                    "feature_set": feature_set,
                    "model": args.model,
                    "n_test": len(test),
                    "positive_rate": float(test["_proxy_target"].mean()),
                    "threshold": threshold,
                    "auc": metrics["auc"],
                    "balanced_accuracy": metrics["balanced_accuracy"],
                    "f1": metrics["f1"],
                    "proxy_leakage_auc_minus_0_5": metrics["auc"] - 0.5,
                    "contribution_band": contribution_band(metrics["auc"]),
                }
            )
    result = pd.DataFrame(rows)
    table_path = ROOT / "results" / "tables" / f"{exp_id}_proxy_leakage.csv"
    write_csv(result, table_path)
    plot_path = ROOT / "results" / "figures" / f"{exp_id}_proxy_leakage_auc.png"
    save_barplot(result, x="target", y="auc", hue="feature_set", path=plot_path, title="Proxy leakage AUC")
    report_path = ROOT / "docs" / "experiments" / "exp_05_proxy_leakage.md"
    report_path.write_text(
        f"""# EXP-05 Proxy Leakage

## Purpose
Test whether non-target variables can recover sensitive or quasi-sensitive attributes after explicit target removal.

## Outputs
- `{table_path.relative_to(ROOT)}`
- `{plot_path.relative_to(ROOT)}`

## Evidence Standard
Proxy AUC 0.55-0.60 = weak, 0.60-0.70 = medium, >0.70 = strong. Medium leakage in behavior-only features supports the claim that learning behaviour is not neutral engagement data.
""",
        encoding="utf-8",
    )
    append_registry(
        ROOT / "docs" / "experiments" / "experiment_registry.md",
        exp_id,
        "proxy-leakage audit",
        "complete",
        strongest_band(result["contribution_band"]) if not result.empty else "none",
        [str(table_path.relative_to(ROOT)), str(plot_path.relative_to(ROOT)), str(report_path.relative_to(ROOT))],
        "Proxy leakage diagnostics generated.",
    )


if __name__ == "__main__":
    main()
