#!/usr/bin/env python3
"""Run data audit OULAD data audit."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data import add_outcome_labels, ensure_project_dirs, load_oulad_tables, outcome_by_group, table_inventory, write_csv
from src.features import build_student_course_dataset
from src.plots import save_barplot
from src.registry import append_registry


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default="OULAD")
    parser.add_argument("--tag", default="initial")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    ensure_project_dirs(ROOT)
    tables = load_oulad_tables(ROOT / args.data_dir)
    info = add_outcome_labels(tables["studentInfo"])
    dataset = build_student_course_dataset(ROOT / args.data_dir)

    table_dir = ROOT / "results" / "tables"
    fig_dir = ROOT / "results" / "figures"
    exp_id = f"exp_02_data_audit_{args.tag}"

    inventory_path = table_dir / f"{exp_id}_table_inventory.csv"
    outcome_path = table_dir / f"{exp_id}_final_result_distribution.csv"
    module_path = table_dir / f"{exp_id}_module_presentation_distribution.csv"
    repeated_path = table_dir / f"{exp_id}_repeated_students.csv"
    vle_path = table_dir / f"{exp_id}_vle_group_summary.csv"

    write_csv(table_inventory(tables), inventory_path)
    write_csv(info["final_result"].value_counts(dropna=False).rename_axis("final_result").reset_index(name="n"), outcome_path)
    write_csv(
        info.groupby(["code_module", "code_presentation"]).size().reset_index(name="n"),
        module_path,
    )
    student_counts = info["id_student"].value_counts()
    repeated = student_counts[student_counts > 1].rename_axis("id_student").reset_index(name="registrations")
    write_csv(repeated, repeated_path)

    group_paths = []
    for group in ["disability", "gender", "age_band", "highest_education", "imd_band", "region"]:
        path = table_dir / f"{exp_id}_outcome_by_{group}.csv"
        write_csv(outcome_by_group(info, group), path)
        group_paths.append(path)

    vle_summary = []
    for group in ["disability", "imd_bucket", "prior_education_bucket", "age_bucket", "final_result"]:
        part = (
            dataset.groupby(group, dropna=False)
            .agg(
                n=("id_student", "size"),
                median_clicks_d30=("vle_clicks_d30", "median"),
                median_active_days_d30=("vle_active_days_d30", "median"),
                median_clicks_d90=("vle_clicks_d90", "median"),
                median_active_days_d90=("vle_active_days_d90", "median"),
            )
            .reset_index()
        )
        part.insert(0, "group_column", group)
        part = part.rename(columns={group: "group"})
        vle_summary.append(part)
    write_csv(__import__("pandas").concat(vle_summary, ignore_index=True), vle_path)

    save_barplot(
        info["final_result"].value_counts().rename_axis("final_result").reset_index(name="n"),
        x="final_result",
        y="n",
        path=fig_dir / f"{exp_id}_final_result_distribution.png",
        title="OULAD final result distribution",
        rotation=20,
    )

    report_path = ROOT / "docs" / "experiments" / "exp_02_data_audit.md"
    report_path.write_text(
        f"""# EXP-02 Data Audit

## Purpose
Understand OULAD structure, label distributions, group composition, VLE coverage, and leakage risks before modelling.

## Main Outputs
- `{inventory_path.relative_to(ROOT)}`
- `{outcome_path.relative_to(ROOT)}`
- `{module_path.relative_to(ROOT)}`
- `{repeated_path.relative_to(ROOT)}`
- `{vle_path.relative_to(ROOT)}`
- group outcome tables: {len(group_paths)}

## Decisions
- Primary label: `unsuccessful = Fail or Withdrawn`.
- Sensitivity labels: `withdrawal`, `fail_only`.
- `date_unregistration` is an outcome-leaking field and must not enter prediction features.

## Next Step
Run `python3 scripts/run_baselines.py --models hgb --feature-sets full sensitive_removed behavior_only`.
""",
        encoding="utf-8",
    )
    append_registry(
        ROOT / "docs" / "experiments" / "experiment_registry.md",
        exp_id,
        "data audit",
        "complete",
        "screening",
        [str(inventory_path.relative_to(ROOT)), str(vle_path.relative_to(ROOT)), str(report_path.relative_to(ROOT))],
        "Initial data audit generated; modelling not yet performed.",
    )


if __name__ == "__main__":
    main()
