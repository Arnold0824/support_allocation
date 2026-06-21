"""Data loading, labels, and audit helpers for OULAD."""

from __future__ import annotations

from pathlib import Path
from typing import Dict

import pandas as pd


OULAD_TABLES = {
    "courses": "courses.csv",
    "assessments": "assessments.csv",
    "vle": "vle.csv",
    "studentInfo": "studentInfo.csv",
    "studentRegistration": "studentRegistration.csv",
    "studentAssessment": "studentAssessment.csv",
    "studentVle": "studentVle.csv",
}

KEYS = ["code_module", "code_presentation", "id_student"]


def project_root() -> Path:
    return Path(__file__).resolve().parents[1]


def load_oulad_tables(data_dir: str | Path = "OULAD") -> Dict[str, pd.DataFrame]:
    """Load all OULAD CSV tables."""
    base = Path(data_dir)
    tables = {}
    for name, filename in OULAD_TABLES.items():
        path = base / filename
        if not path.exists():
            raise FileNotFoundError(f"Missing OULAD table: {path}")
        tables[name] = pd.read_csv(path)
    return tables


def add_outcome_labels(student_info: pd.DataFrame) -> pd.DataFrame:
    """Add label variants used in sensitivity analyses."""
    df = student_info.copy()
    df["y_unsuccessful"] = df["final_result"].isin(["Fail", "Withdrawn"]).astype(int)
    df["y_withdrawal"] = (df["final_result"] == "Withdrawn").astype(int)
    df["y_fail_only"] = (df["final_result"] == "Fail").astype(int)
    return df


def ensure_project_dirs(root: str | Path = ".") -> None:
    """Create expected output directories."""
    root = Path(root)
    for rel in [
        "docs/literature",
        "docs/methods",
        "docs/experiments",
        "docs/evidence",
        "docs/paper",
        "goals/analysis_outputs",
        "goals/analysis_outputs",
        "goals/analysis_outputs",
        "goals/analysis_outputs",
        "goals/analysis_outputs",
        "goals/analysis_outputs",
        "goals/analysis_outputs",
        "goals/analysis_outputs",
        "results/tables",
        "results/figures",
        "results/runs",
        "scripts",
        "src",
        "tests",
    ]:
        (root / rel).mkdir(parents=True, exist_ok=True)


def table_inventory(tables: Dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Return shape, column, and missingness inventory for raw OULAD tables."""
    rows = []
    for name, df in tables.items():
        rows.append(
            {
                "table": name,
                "rows": len(df),
                "columns": len(df.columns),
                "column_names": ", ".join(df.columns),
                "missing_cells": int(df.isna().sum().sum()),
            }
        )
    return pd.DataFrame(rows)


def outcome_by_group(student_info: pd.DataFrame, group_col: str, label_col: str = "y_unsuccessful") -> pd.DataFrame:
    """Describe outcome prevalence by group."""
    if label_col not in student_info.columns:
        student_info = add_outcome_labels(student_info)
    out = (
        student_info.groupby(group_col, dropna=False)
        .agg(n=(label_col, "size"), unsuccessful_rate=(label_col, "mean"))
        .reset_index()
        .sort_values("unsuccessful_rate", ascending=False)
    )
    return out


def write_csv(df: pd.DataFrame, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
