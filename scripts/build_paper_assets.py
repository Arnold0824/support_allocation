#!/usr/bin/env python3
"""Build publication-ready tables and figures from audited experiment outputs."""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data import ensure_project_dirs, write_csv


TABLE_DIR = ROOT / "results" / "paper_tables"
FIGURE_DIR = ROOT / "results" / "paper_figures"
DOC_PATH = ROOT / "docs" / "paper" / "table_figure_inventory.md"

CB = ["#0077BB", "#EE7733", "#009988", "#CC3311", "#BBBBBB", "#000000"]


def configure_plots() -> None:
    matplotlib.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "font.size": 9,
            "axes.titlesize": 11,
            "axes.labelsize": 10,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "legend.fontsize": 8,
            "figure.dpi": 300,
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )


def pct(x: float) -> float:
    return round(float(x) * 100.0, 1)


def label_feature_set(value: str) -> str:
    return {
        "full": "Full",
        "sensitive_removed": "Sensitive removed",
        "behavior_only": "Behaviour only",
        "proxy_controlled": "Proxy controlled",
    }.get(value, value)


def feature_order(value: str) -> int:
    return {
        "full": 0,
        "sensitive_removed": 1,
        "behavior_only": 2,
        "proxy_controlled": 3,
    }.get(value, 99)


def save_table(df: pd.DataFrame, name: str) -> Path:
    path = TABLE_DIR / name
    write_csv(df, path)
    return path


def save_markdown_table(df: pd.DataFrame, name: str) -> Path:
    path = TABLE_DIR / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(markdown_table(df), encoding="utf-8")
    return path


def markdown_table(df: pd.DataFrame) -> str:
    """Render a small Markdown table without pandas optional dependencies."""
    headers = [str(col) for col in df.columns]
    rows = [[format_markdown_cell(value) for value in row] for row in df.to_numpy()]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines) + "\n"


def format_markdown_cell(value) -> str:
    if pd.isna(value):
        return ""
    if isinstance(value, float):
        return f"{value:.3f}".rstrip("0").rstrip(".")
    return str(value).replace("\n", " ").replace("|", "\\|")


def build_model_performance_table() -> tuple[pd.DataFrame, list[Path]]:
    source = pd.read_csv(ROOT / "results" / "tables" / "exp_03_baseline_fairness_full_v2_overall.csv")
    keep = source[(source["label"] == "unsuccessful") & (source["split"] == "student_group")].copy()
    keep = keep[["feature_set", "model", "auc", "balanced_accuracy", "f1", "brier", "n_features"]]
    keep["Feature set"] = keep["feature_set"].map(label_feature_set)
    keep["Model"] = keep["model"].map({"logreg": "Logistic regression", "random_forest": "Random forest", "hgb": "HistGradientBoosting"})
    for col in ["auc", "balanced_accuracy", "f1", "brier"]:
        keep[col] = keep[col].round(3)
    out = keep[["Feature set", "Model", "auc", "balanced_accuracy", "f1", "brier", "n_features"]].rename(
        columns={
            "auc": "AUC",
            "balanced_accuracy": "Balanced accuracy",
            "f1": "F1",
            "brier": "Brier score",
            "n_features": "Number of features",
        }
    )
    out["_order"] = keep["feature_set"].map(feature_order)
    out = out.sort_values(["_order", "AUC", "Model"], ascending=[True, False, True]).drop(columns=["_order"]).reset_index(drop=True)
    return out, [
        save_table(out, "table_01_model_performance.csv"),
        save_markdown_table(out, "table_01_model_performance.md"),
    ]


def build_bootstrap_gap_table() -> tuple[pd.DataFrame, list[Path]]:
    source = pd.read_csv(ROOT / "results" / "tables" / "exp_08_topk_bootstrap_full_v2_ci.csv")
    keep = source[
        (source["group_column"] == "highest_education")
        & (source["metric"] == "support_recall")
        & (source["feature_set"].isin(["full", "sensitive_removed", "behavior_only"]))
    ].copy()
    keep["Feature set"] = keep["feature_set"].map(label_feature_set)
    keep["Top-k list"] = keep["k"].map(lambda x: f"{int(round(float(x) * 100))}%")
    keep["Observed gap (pp)"] = keep["observed_gap"].map(pct)
    keep["95% CI low (pp)"] = keep["ci_low"].map(pct)
    keep["95% CI high (pp)"] = keep["ci_high"].map(pct)
    keep["Max group"] = keep["observed_max_group"]
    keep["Min group"] = keep["observed_min_group"]
    keep["Evidence band"] = keep["evidence_band"]
    keep["_feature_order"] = source.loc[keep.index, "feature_set"].map(feature_order)
    keep["_k_order"] = source.loc[keep.index, "k"]
    out = keep[
        [
            "_feature_order",
            "_k_order",
            "Feature set",
            "Top-k list",
            "Observed gap (pp)",
            "95% CI low (pp)",
            "95% CI high (pp)",
            "Max group",
            "Min group",
            "Evidence band",
        ]
    ].sort_values(["_feature_order", "_k_order"]).drop(columns=["_feature_order", "_k_order"]).reset_index(drop=True)
    return out, [
        save_table(out, "table_02_bootstrap_support_recall_gaps.csv"),
        save_markdown_table(out, "table_02_bootstrap_support_recall_gaps.md"),
    ]


def metric_label(value: str) -> str:
    return {
        "false_alarm_burden": "False-alarm burden",
        "resource_share": "Resource share",
        "selected_rate": "Selected rate",
        "support_recall": "Support recall",
    }.get(value, value)


def metric_order(value: str) -> int:
    return {
        "false_alarm_burden": 0,
        "resource_share": 1,
        "selected_rate": 2,
        "support_recall": 3,
    }.get(value, 99)


def yes_no(value) -> str:
    return "Yes" if bool(value) else "No"


def secondary_intervention_metrics_table_from_bootstrap(source: pd.DataFrame) -> pd.DataFrame:
    """Prepare non-primary top-k intervention metrics for supplementary reporting."""
    keep = source[
        (source["group_column"] == "highest_education")
        & (source["metric"].isin(["false_alarm_burden", "resource_share", "selected_rate"]))
        & (source["feature_set"].isin(["full", "sensitive_removed", "behavior_only"]))
    ].copy()
    keep["Feature set"] = keep["feature_set"].map(label_feature_set)
    keep["Top-k list"] = keep["k"].map(lambda x: f"{int(round(float(x) * 100))}%")
    keep["Metric"] = keep["metric"].map(metric_label)
    keep["Observed gap (pp)"] = keep["observed_gap"].map(pct)
    keep["95% CI low (pp)"] = keep["ci_low"].map(pct)
    keep["95% CI high (pp)"] = keep["ci_high"].map(pct)
    keep["Max group"] = keep["observed_max_group"]
    keep["Min group"] = keep["observed_min_group"]
    keep["Evidence band"] = keep["evidence_band"]
    keep["Practical 10pp supported"] = keep["practical_10pp_supported"].map(yes_no)
    keep["_feature_order"] = keep["feature_set"].map(feature_order)
    keep["_metric_order"] = keep["metric"].map(metric_order)
    keep["_k_order"] = keep["k"]
    out = keep[
        [
            "_feature_order",
            "_metric_order",
            "_k_order",
            "Feature set",
            "Top-k list",
            "Metric",
            "Observed gap (pp)",
            "95% CI low (pp)",
            "95% CI high (pp)",
            "Max group",
            "Min group",
            "Evidence band",
            "Practical 10pp supported",
        ]
    ].sort_values(["_feature_order", "_metric_order", "_k_order"]).drop(
        columns=["_feature_order", "_metric_order", "_k_order"]
    ).reset_index(drop=True)
    return out


def build_secondary_intervention_metrics_table() -> tuple[pd.DataFrame, list[Path]]:
    source = pd.read_csv(ROOT / "results" / "tables" / "exp_08_topk_bootstrap_full_v2_ci.csv")
    out = secondary_intervention_metrics_table_from_bootstrap(source)
    return out, [
        save_table(out, "table_s04_secondary_intervention_metrics.csv"),
        save_markdown_table(out, "table_s04_secondary_intervention_metrics.md"),
    ]


def ci_range_pp(low: float, high: float) -> str:
    return f"{pct(low)} to {pct(high)}"


def metric_mismatch_interpretation(auc_gap_pp: float, support_gap_pp: float, ci_low_pp: float) -> str:
    if auc_gap_pp < 5 and support_gap_pp >= 10 and ci_low_pp >= 10:
        return "small AUC gap but strong intervention support-recall gap"
    if support_gap_pp >= 10 and ci_low_pp >= 10:
        return "standard gaps and intervention gap both warrant monitoring"
    if support_gap_pp >= 10:
        return "intervention point estimate is practical but uncertainty is weaker"
    return "no strong top-k intervention mismatch signal"


def metric_mismatch_table_from_sources(standard_gaps: pd.DataFrame, bootstrap: pd.DataFrame) -> pd.DataFrame:
    """Compare standard subgroup fairness gaps with top-k intervention gaps."""
    feature_sets = ["full", "sensitive_removed", "behavior_only"]
    standard = standard_gaps[
        (standard_gaps["label"] == "unsuccessful")
        & (standard_gaps["split"] == "student_group")
        & (standard_gaps["model"] == "hgb")
        & (standard_gaps["group_column"] == "highest_education")
        & (standard_gaps["feature_set"].isin(feature_sets))
    ].copy()
    boot = bootstrap[
        (bootstrap["group_column"] == "highest_education")
        & (bootstrap["metric"] == "support_recall")
        & (bootstrap["k"].astype(float).round(2) == 0.10)
        & (bootstrap["feature_set"].isin(feature_sets))
    ].copy()
    rows = []
    for feature_set in feature_sets:
        standard_part = standard[standard["feature_set"] == feature_set].set_index("metric")
        boot_part = boot[boot["feature_set"] == feature_set]
        if boot_part.empty:
            continue
        support = boot_part.iloc[0]

        def gap_for(metric: str) -> float:
            if metric not in standard_part.index:
                return float("nan")
            return pct(standard_part.loc[metric, "gap"])

        auc_gap = gap_for("auc")
        fnr_gap = gap_for("fnr")
        fpr_gap = gap_for("fpr")
        calibration_gap = gap_for("calibration_gap")
        support_gap = pct(support["observed_gap"])
        ci_low = pct(support["ci_low"])
        ci_high = pct(support["ci_high"])
        rows.append(
            {
                "_feature_order": feature_order(feature_set),
                "Feature set": label_feature_set(feature_set),
                "Standard AUC gap (pp)": auc_gap,
                "Standard FNR gap (pp)": fnr_gap,
                "Standard FPR gap (pp)": fpr_gap,
                "Calibration gap (pp)": calibration_gap,
                "Top-10% support-recall gap (pp)": support_gap,
                "Top-10% support-recall 95% CI (pp)": f"{ci_low} to {ci_high}",
                "Top-10% evidence band": support["evidence_band"],
                "Interpretation": metric_mismatch_interpretation(auc_gap, support_gap, ci_low),
            }
        )
    return pd.DataFrame(rows).sort_values("_feature_order").drop(columns=["_feature_order"]).reset_index(drop=True)


def build_metric_mismatch_table() -> tuple[pd.DataFrame, list[Path]]:
    standard_gaps = pd.read_csv(ROOT / "results" / "tables" / "exp_03_baseline_fairness_full_v2_gaps.csv")
    bootstrap = pd.read_csv(ROOT / "results" / "tables" / "exp_08_topk_bootstrap_full_v2_ci.csv")
    out = metric_mismatch_table_from_sources(standard_gaps, bootstrap)
    return out, [
        save_table(out, "table_s05_metric_mismatch.csv"),
        save_markdown_table(out, "table_s05_metric_mismatch.md"),
    ]


def _first_claim_row(source: pd.DataFrame, claim: str) -> pd.Series | None:
    if source.empty or "candidate_claim" not in source.columns:
        return None
    rows = source[source["candidate_claim"] == claim]
    if rows.empty:
        return None
    return rows.iloc[0]


def _paper_row(component: str, row: pd.Series | None, fallback: str) -> dict[str, str]:
    if row is None:
        return {
            "Audit component": component,
            "Rating": "not generated",
            "Evidence": fallback,
            "Manuscript use": "Do not cite until the corresponding external protocol-transfer audit output is regenerated.",
        }
    return {
        "Audit component": component,
        "Rating": str(row.get("rating", "")),
        "Evidence": str(row.get("evidence", "")),
        "Manuscript use": str(row.get("next_action", "")),
    }


def uci_protocol_transfer_table_from_sources(
    strength: pd.DataFrame,
    frontier_strength: pd.DataFrame,
    *,
    sensitivity_strengths: dict[str, pd.DataFrame] | None = None,
) -> pd.DataFrame:
    """Build the publication-ready external protocol-transfer audit UCI protocol-transfer summary table."""
    rows: list[dict[str, str]] = [
        _paper_row(
            "UCI protocol transfer",
            _first_claim_row(strength, "phase16_uci_protocol_transfer"),
            "Missing external protocol-transfer audit UCI protocol-transfer strength row.",
        ),
        _paper_row(
            "Constrained allocation frontier",
            _first_claim_row(frontier_strength, "phase16_uci_constrained_allocation_tradeoff_boundary"),
            "Missing external protocol-transfer audit UCI constrained-frontier strength row.",
        ),
        _paper_row(
            "Course-composition mechanism",
            _first_claim_row(strength, "phase16_uci_course_composition_mechanism"),
            "Missing external protocol-transfer audit UCI course-composition strength row.",
        ),
    ]
    for label, frame in (sensitivity_strengths or {}).items():
        row = _first_claim_row(frame, "phase16_uci_protocol_transfer")
        rows.append(
            _paper_row(
                f"Label sensitivity: {label}" if "Label" not in label and "Dropout" in label else label,
                row,
                f"Missing external protocol-transfer audit sensitivity strength row for {label}.",
            )
        )
    return pd.DataFrame(rows)


def _read_optional_strength(path: Path) -> pd.DataFrame | None:
    if not path.exists():
        return None
    return pd.read_csv(path)


def build_uci_protocol_transfer_table() -> tuple[pd.DataFrame, list[Path]]:
    strength = pd.read_csv(ROOT / "results" / "tables" / "exp_16_uci_protocol_transfer_v1_strength.csv")
    frontier_strength = pd.read_csv(ROOT / "results" / "tables" / "exp_16_uci_protocol_transfer_v1_frontier_strength.csv")
    sensitivity_strengths: dict[str, pd.DataFrame] = {}
    for label, filename in [
        ("Label sensitivity: Dropout vs Graduate", "exp_16_uci_protocol_transfer_label_graduate_v1_strength.csv"),
        ("Group-axis sensitivity: financial status", "exp_16_uci_protocol_transfer_group_financial_v1_strength.csv"),
        ("Group-axis sensitivity: age at entry", "exp_16_uci_protocol_transfer_group_age_v1_strength.csv"),
    ]:
        frame = _read_optional_strength(ROOT / "results" / "tables" / filename)
        if frame is not None:
            sensitivity_strengths[label] = frame
    out = uci_protocol_transfer_table_from_sources(
        strength,
        frontier_strength,
        sensitivity_strengths=sensitivity_strengths,
    )
    return out, [
        save_table(out, "table_s06_uci_protocol_transfer.csv"),
        save_markdown_table(out, "table_s06_uci_protocol_transfer.md"),
    ]


def capacity_sensitivity_table_from_sources(source: pd.DataFrame) -> pd.DataFrame:
    """Format the capacity-sensitivity audit capacity-sensitivity table for supplementary reporting."""
    if source.empty:
        return pd.DataFrame()
    keep = source.copy()
    ordered = [
        "Dataset",
        "Capacity scenario",
        "Top-k list",
        "Best constrained policy",
        "Constraint-pass share",
        "Mean resource-gap delta (pp)",
        "Mean support-recall loss (pp)",
        "Mean false-alarm gap increase (pp)",
        "Interpretation",
    ]
    for column in ordered:
        if column not in keep.columns:
            keep[column] = ""
    return keep[ordered].reset_index(drop=True)


def build_capacity_sensitivity_table() -> tuple[pd.DataFrame, list[Path]]:
    source = pd.read_csv(ROOT / "results" / "paper_tables" / "table_s07_capacity_sensitivity.csv")
    out = capacity_sensitivity_table_from_sources(source)
    return out, [
        save_table(out, "table_s07_capacity_sensitivity.csv"),
        save_markdown_table(out, "table_s07_capacity_sensitivity.md"),
    ]


def build_timing_table() -> tuple[pd.DataFrame, list[Path]]:
    source = pd.read_csv(ROOT / "results" / "tables" / "exp_08_window_robustness_full_v1_summary.csv")
    auc = source[(source["table"] == "overall") & (source["metric"] == "auc")].copy()
    auc = auc[["window", "feature_set", "mean", "min", "max"]].rename(
        columns={"mean": "AUC mean", "min": "AUC min", "max": "AUC max"}
    )
    gap = source[
        (source["table"] == "topk_gap")
        & (source["metric"] == "support_recall_gap")
        & (source["group_column"] == "highest_education")
        & (source["k"].isin([0.10, 0.20]))
    ].copy()
    gap = gap[["window", "feature_set", "k", "mean", "min", "max"]].copy()
    rows = []
    for keys, part in gap.groupby(["window", "feature_set"]):
        window, feature_set = keys
        row = {"window": window, "feature_set": feature_set}
        for k in [0.10, 0.20]:
            k_part = part[part["k"] == k]
            if k_part.empty:
                continue
            prefix = f"Top-{int(k * 100)}% gap"
            row[f"{prefix} mean (pp)"] = pct(k_part.iloc[0]["mean"])
            row[f"{prefix} min (pp)"] = pct(k_part.iloc[0]["min"])
            row[f"{prefix} max (pp)"] = pct(k_part.iloc[0]["max"])
        rows.append(row)
    wide = pd.DataFrame(rows)
    merged = auc.merge(wide, on=["window", "feature_set"], how="left")
    merged["Feature set"] = merged["feature_set"].map(label_feature_set)
    merged["Window day"] = merged["window"].astype(int)
    for col in merged.columns:
        if col.startswith("AUC"):
            merged[col] = merged[col].round(3)
    merged["_feature_order"] = merged["feature_set"].map(feature_order)
    ordered_cols = [
        "Window day",
        "Feature set",
        "AUC mean",
        "AUC min",
        "AUC max",
        "Top-10% gap mean (pp)",
        "Top-10% gap min (pp)",
        "Top-10% gap max (pp)",
        "Top-20% gap mean (pp)",
        "Top-20% gap min (pp)",
        "Top-20% gap max (pp)",
        "_feature_order",
    ]
    out = merged[ordered_cols].sort_values(["Window day", "_feature_order"]).drop(columns=["_feature_order"]).reset_index(drop=True)
    return out, [
        save_table(out, "table_03_timing_robustness.csv"),
        save_markdown_table(out, "table_03_timing_robustness.md"),
    ]


def build_lomo_table() -> tuple[pd.DataFrame, list[Path]]:
    overall = pd.read_csv(ROOT / "results" / "tables" / "exp_08_lomo_robustness_full_v1_overall.csv")
    gaps = pd.read_csv(ROOT / "results" / "tables" / "exp_08_lomo_robustness_full_v1_topk_gaps.csv")
    gap10 = gaps[gaps["k"] == 0.10][["heldout_module", "feature_set", "support_recall_gap"]].copy()
    merged = overall.merge(gap10, on=["heldout_module", "feature_set"], how="left")
    merged["Feature set"] = merged["feature_set"].map(label_feature_set)
    merged["Held-out module"] = merged["heldout_module"]
    merged["AUC"] = merged["auc"].round(3)
    merged["Brier score"] = merged["brier"].round(3)
    merged["Test rows"] = merged["test_rows"].astype(int)
    merged["Top-10% support-recall gap (pp)"] = merged["support_recall_gap"].map(pct)
    merged["Boundary note"] = np.where(merged["auc"] < 0.75, "AUC below 0.75", "")
    out = merged[
        [
            "Held-out module",
            "Feature set",
            "Test rows",
            "AUC",
            "Brier score",
            "Top-10% support-recall gap (pp)",
            "Boundary note",
        ]
    ].sort_values(["Held-out module", "Feature set"]).reset_index(drop=True)
    return out, [
        save_table(out, "table_04_lomo_boundary.csv"),
        save_markdown_table(out, "table_04_lomo_boundary.md"),
    ]


def build_proxy_table() -> tuple[pd.DataFrame, list[Path]]:
    source = pd.read_csv(ROOT / "results" / "tables" / "exp_05_proxy_leakage_full_v2_proxy_leakage.csv")
    keep = source[source["feature_set"].isin(["behavior_only", "all_except_target"])].copy()
    keep["Feature set"] = keep["feature_set"].map(
        {"behavior_only": "Behaviour only", "all_except_target": "All except target"}
    )
    keep["Proxy target"] = keep["target"]
    keep["AUC"] = keep["auc"].round(3)
    keep["AUC - 0.50"] = keep["proxy_leakage_auc_minus_0_5"].round(3)
    keep["Contribution band"] = keep["contribution_band"]
    out = keep[["Proxy target", "Feature set", "AUC", "AUC - 0.50", "Contribution band"]].sort_values(
        ["Proxy target", "Feature set"]
    )
    return out, [
        save_table(out, "table_05_proxy_leakage.csv"),
        save_markdown_table(out, "table_05_proxy_leakage.md"),
    ]


def proxy_mechanism_interpretation(registration_increment_pp: float, all_increment_pp: float) -> str:
    if abs(registration_increment_pp) < 1 and all_increment_pp >= 5:
        return "registration adds little; non-behaviour social/context features add most extra leakage"
    if registration_increment_pp >= 5:
        return "registration timing adds material leakage beyond behaviour"
    if all_increment_pp >= 5:
        return "all-except-target features add material leakage beyond behaviour"
    return "behaviour trace explains most observed proxy leakage"


def proxy_mechanism_table_from_source(source: pd.DataFrame) -> pd.DataFrame:
    """Summarise proxy-leakage feature-block increments for supplementary reporting."""
    required_sets = ["behavior_only", "behavior_plus_registration", "all_except_target"]
    rows = []
    for target, part in source.groupby("target"):
        by_set = part.set_index("feature_set")
        if not all(feature_set in by_set.index for feature_set in required_sets):
            continue
        behaviour_auc = float(by_set.loc["behavior_only", "auc"])
        registration_auc = float(by_set.loc["behavior_plus_registration", "auc"])
        all_auc = float(by_set.loc["all_except_target", "auc"])
        registration_increment_pp = pct(registration_auc - behaviour_auc)
        all_increment_pp = pct(all_auc - behaviour_auc)
        rows.append(
            {
                "Proxy target": target,
                "Behaviour-only AUC": round(behaviour_auc, 3),
                "Behaviour+registration AUC": round(registration_auc, 3),
                "All-except-target AUC": round(all_auc, 3),
                "Registration increment over behaviour (pp)": registration_increment_pp,
                "All-except-target increment over behaviour (pp)": all_increment_pp,
                "Behaviour-only band": by_set.loc["behavior_only", "contribution_band"],
                "All-except-target band": by_set.loc["all_except_target", "contribution_band"],
                "Mechanism interpretation": proxy_mechanism_interpretation(
                    registration_increment_pp,
                    all_increment_pp,
                ),
            }
        )
    return pd.DataFrame(rows).sort_values("Proxy target").reset_index(drop=True)


def build_proxy_mechanism_table() -> tuple[pd.DataFrame, list[Path]]:
    source = pd.read_csv(ROOT / "results" / "tables" / "exp_05_proxy_leakage_full_v2_proxy_leakage.csv")
    out = proxy_mechanism_table_from_source(source)
    return out, [
        save_table(out, "table_s03_proxy_mechanism.csv"),
        save_markdown_table(out, "table_s03_proxy_mechanism.md"),
    ]


def build_highest_education_denominator_table() -> tuple[pd.DataFrame, list[Path]]:
    frames = []
    for feature_set, filename in [
        ("full", "exp_04_intervention_fairness_full_v2_hgb_full_topk.csv"),
        ("sensitive_removed", "exp_04_intervention_fairness_full_v2_hgb_sensitive_removed_topk.csv"),
    ]:
        source = pd.read_csv(ROOT / "results" / "tables" / filename)
        keep = source[
            (source["label"] == "unsuccessful")
            & (source["model"] == "hgb")
            & (source["group_column"] == "highest_education")
            & (source["k"].isin([0.05, 0.10]))
        ].copy()
        keep["feature_set"] = feature_set
        frames.append(keep)
    combined = pd.concat(frames, ignore_index=True)
    combined["Feature set"] = combined["feature_set"].map(label_feature_set)
    combined["Top-k list"] = combined["k"].map(lambda x: f"{int(round(float(x) * 100))}%")
    combined["Highest-education group"] = combined["group"]
    combined["Group rows"] = combined["n"].astype(int)
    combined["Unsuccessful base rate (%)"] = combined["base_rate"].map(pct)
    combined["Selected rows"] = (combined["selected_rate"] * combined["n"]).round(0).astype(int)
    combined["Selected rate (%)"] = combined["selected_rate"].map(pct)
    combined["Support recall (%)"] = combined["support_recall"].map(pct)
    combined["Benefit count"] = combined["benefit_count"].round(0).astype(int)
    combined["Burden count"] = combined["burden_count"].round(0).astype(int)
    combined["_feature_order"] = combined["feature_set"].map(feature_order)
    combined["_k_order"] = combined["k"]
    group_order = {
        "No Formal quals": 0,
        "Lower Than A Level": 1,
        "A Level or Equivalent": 2,
        "HE Qualification": 3,
        "Post Graduate Qualification": 4,
    }
    combined["_group_order"] = combined["group"].map(group_order).fillna(99)
    out = combined[
        [
            "_feature_order",
            "_k_order",
            "_group_order",
            "Feature set",
            "Top-k list",
            "Highest-education group",
            "Group rows",
            "Unsuccessful base rate (%)",
            "Selected rows",
            "Selected rate (%)",
            "Support recall (%)",
            "Benefit count",
            "Burden count",
        ]
    ].sort_values(["_feature_order", "_k_order", "_group_order"]).drop(
        columns=["_feature_order", "_k_order", "_group_order"]
    ).reset_index(drop=True)
    return out, [
        save_table(out, "table_s01_highest_education_denominators.csv"),
        save_markdown_table(out, "table_s01_highest_education_denominators.md"),
    ]


def count_fraction(value, total) -> str:
    if pd.isna(value) or pd.isna(total):
        return ""
    return f"{int(float(value))}/{int(float(total))}"


def boundary_interpretation(auc_count: float, gap_count: float, total: float) -> str:
    if pd.isna(auc_count) or pd.isna(gap_count) or pd.isna(total) or float(total) == 0:
        return "insufficient cross-module timing evidence"
    auc_count = float(auc_count)
    gap_count = float(gap_count)
    total = float(total)
    if auc_count == total and gap_count == total:
        return "stable cross-module timing evidence"
    if auc_count < total / 2 and gap_count < total / 2:
        return "weak cross-module timing evidence"
    return "mixed cross-module timing evidence"


def lomo_window_boundary_table_from_summary(source: pd.DataFrame) -> pd.DataFrame:
    """Summarise LOMO timing-window robustness as publication-ready boundary evidence."""
    summary = source.copy()
    summary["k_numeric"] = pd.to_numeric(summary.get("k"), errors="coerce")
    overall = summary[(summary["table"] == "overall") & (summary["metric"] == "auc")].copy()
    gaps = summary[
        (summary["table"] == "topk_gap")
        & (summary["metric"] == "support_recall_gap")
        & (summary["group_column"] == "highest_education")
        & (summary["k_numeric"].round(2) == 0.10)
    ].copy()
    overall = overall[
        [
            "window",
            "feature_set",
            "mean",
            "min",
            "max",
            "n_modules",
            "n_modules_ge_075",
            "n_modules_ge_080",
        ]
    ].rename(
        columns={
            "mean": "auc_mean",
            "min": "auc_min",
            "max": "auc_max",
            "n_modules": "auc_n_modules",
            "n_modules_ge_075": "auc_n_modules_ge_075",
            "n_modules_ge_080": "auc_n_modules_ge_080",
        }
    )
    gaps = gaps[
        [
            "window",
            "feature_set",
            "mean",
            "min",
            "max",
            "n_modules",
            "n_modules_ge_010",
            "n_modules_ge_015",
        ]
    ].rename(
        columns={
            "mean": "gap_mean",
            "min": "gap_min",
            "max": "gap_max",
            "n_modules": "gap_n_modules",
            "n_modules_ge_010": "gap_n_modules_ge_010",
            "n_modules_ge_015": "gap_n_modules_ge_015",
        }
    )
    merged = overall.merge(gaps, on=["window", "feature_set"], how="inner")
    merged["Window day"] = merged["window"].astype(int)
    merged["Feature set"] = merged["feature_set"].map(label_feature_set)
    merged["AUC mean"] = merged["auc_mean"].round(3)
    merged["AUC min"] = merged["auc_min"].round(3)
    merged["AUC max"] = merged["auc_max"].round(3)
    merged["Modules with AUC >= 0.75"] = [
        count_fraction(count, total) for count, total in zip(merged["auc_n_modules_ge_075"], merged["auc_n_modules"])
    ]
    merged["Modules with AUC >= 0.80"] = [
        count_fraction(count, total) for count, total in zip(merged["auc_n_modules_ge_080"], merged["auc_n_modules"])
    ]
    merged["Top-10% gap mean (pp)"] = merged["gap_mean"].map(pct)
    merged["Top-10% gap min (pp)"] = merged["gap_min"].map(pct)
    merged["Top-10% gap max (pp)"] = merged["gap_max"].map(pct)
    merged["Modules with top-10% gap >= 10pp"] = [
        count_fraction(count, total) for count, total in zip(merged["gap_n_modules_ge_010"], merged["gap_n_modules"])
    ]
    merged["Modules with top-10% gap >= 15pp"] = [
        count_fraction(count, total) for count, total in zip(merged["gap_n_modules_ge_015"], merged["gap_n_modules"])
    ]
    merged["Boundary interpretation"] = [
        boundary_interpretation(auc_count, gap_count, total)
        for auc_count, gap_count, total in zip(
            merged["auc_n_modules_ge_075"], merged["gap_n_modules_ge_010"], merged["auc_n_modules"]
        )
    ]
    merged["_feature_order"] = merged["feature_set"].map(feature_order)
    out = merged[
        [
            "Window day",
            "Feature set",
            "AUC mean",
            "AUC min",
            "AUC max",
            "Modules with AUC >= 0.75",
            "Modules with AUC >= 0.80",
            "Top-10% gap mean (pp)",
            "Top-10% gap min (pp)",
            "Top-10% gap max (pp)",
            "Modules with top-10% gap >= 10pp",
            "Modules with top-10% gap >= 15pp",
            "Boundary interpretation",
            "_feature_order",
        ]
    ].sort_values(["Window day", "_feature_order"]).drop(columns=["_feature_order"]).reset_index(drop=True)
    return out


def build_lomo_window_boundary_table() -> tuple[pd.DataFrame, list[Path]]:
    source = pd.read_csv(ROOT / "results" / "tables" / "exp_08_lomo_window_robustness_full_v1_summary.csv")
    out = lomo_window_boundary_table_from_summary(source)
    return out, [
        save_table(out, "table_s02_lomo_window_boundary.csv"),
        save_markdown_table(out, "table_s02_lomo_window_boundary.md"),
    ]


def figure_01_bootstrap_ci() -> list[Path]:
    source = pd.read_csv(ROOT / "results" / "tables" / "exp_08_topk_bootstrap_full_v2_ci.csv")
    df = source[
        (source["group_column"] == "highest_education")
        & (source["metric"] == "support_recall")
        & (source["feature_set"].isin(["full", "sensitive_removed", "behavior_only"]))
    ].copy()
    order = ["full", "sensitive_removed", "behavior_only"]
    fig, ax = plt.subplots(figsize=(6.9, 4.6))
    offsets = {"full": -0.018, "sensitive_removed": 0.0, "behavior_only": 0.018}
    markers = {"full": "o", "sensitive_removed": "s", "behavior_only": "^"}
    colors = {"full": CB[0], "sensitive_removed": CB[1], "behavior_only": CB[2]}
    for feature_set in order:
        part = df[df["feature_set"] == feature_set].sort_values("k")
        x = part["k"].to_numpy() * 100 + offsets[feature_set] * 100
        y = part["observed_gap"].to_numpy() * 100
        low = part["ci_low"].to_numpy() * 100
        high = part["ci_high"].to_numpy() * 100
        ax.errorbar(
            x,
            y,
            yerr=[y - low, high - y],
            fmt=markers[feature_set],
            color=colors[feature_set],
            capsize=3,
            linewidth=1.2,
            markersize=5,
            label=label_feature_set(feature_set),
        )
    ax.axhline(10, color="#555555", linestyle="--", linewidth=0.9, label="10 pp threshold")
    ax.set_xlabel("Top-k support list size (%)")
    ax.set_ylabel("Support-recall gap (percentage points)")
    ax.set_xticks([5, 10, 20, 30])
    ax.set_ylim(0, max(60, df["ci_high"].max() * 110))
    ax.legend(frameon=False, ncol=2)
    ax.grid(axis="y", alpha=0.18)
    return save_figure(fig, "figure_01_bootstrap_ci")


def figure_02_window_robustness() -> list[Path]:
    source = pd.read_csv(ROOT / "results" / "tables" / "exp_08_window_robustness_full_v1_summary.csv")
    auc = source[(source["table"] == "overall") & (source["metric"] == "auc")].copy()
    gap = source[
        (source["table"] == "topk_gap")
        & (source["metric"] == "support_recall_gap")
        & (source["group_column"] == "highest_education")
        & (source["k"] == 0.10)
    ].copy()
    fig, axes = plt.subplots(1, 2, figsize=(6.9, 3.9), sharex=True)
    for feature_set, color, marker in [("full", CB[0], "o"), ("sensitive_removed", CB[1], "s"), ("behavior_only", CB[2], "^")]:
        part = auc[auc["feature_set"] == feature_set].sort_values("window")
        axes[0].plot(part["window"], part["mean"], marker=marker, color=color, linewidth=1.4, label=label_feature_set(feature_set))
        axes[0].fill_between(part["window"], part["min"], part["max"], color=color, alpha=0.12)
        part_gap = gap[gap["feature_set"] == feature_set].sort_values("window")
        axes[1].plot(part_gap["window"], part_gap["mean"] * 100, marker=marker, color=color, linewidth=1.4, label=label_feature_set(feature_set))
        axes[1].fill_between(part_gap["window"], part_gap["min"] * 100, part_gap["max"] * 100, color=color, alpha=0.12)
    axes[0].axhline(0.75, color="#555555", linestyle="--", linewidth=0.9)
    axes[0].set_ylabel("AUC")
    axes[0].set_xlabel("Course day")
    axes[0].set_title("Predictive usability")
    axes[1].axhline(10, color="#555555", linestyle="--", linewidth=0.9)
    axes[1].set_ylabel("Top-10% support-recall gap (pp)")
    axes[1].set_xlabel("Course day")
    axes[1].set_title("Intervention gap")
    for ax in axes:
        ax.set_xticks([0, 30, 60, 90])
        ax.grid(axis="y", alpha=0.18)
    axes[1].legend(frameon=False, loc="best")
    return save_figure(fig, "figure_02_window_robustness")


def figure_03_lomo_boundary() -> list[Path]:
    overall = pd.read_csv(ROOT / "results" / "tables" / "exp_08_lomo_robustness_full_v1_overall.csv")
    gaps = pd.read_csv(ROOT / "results" / "tables" / "exp_08_lomo_robustness_full_v1_topk_gaps.csv")
    gap10 = gaps[gaps["k"] == 0.10][["heldout_module", "feature_set", "support_recall_gap"]]
    merged = overall.merge(gap10, on=["heldout_module", "feature_set"], how="left")
    modules = sorted(merged["heldout_module"].unique())
    x = np.arange(len(modules))
    width = 0.34
    fig, axes = plt.subplots(2, 1, figsize=(6.9, 6.0), sharex=True)
    for i, (feature_set, color) in enumerate([("full", CB[0]), ("sensitive_removed", CB[1])]):
        part = merged[merged["feature_set"] == feature_set].set_index("heldout_module").loc[modules]
        offset = (i - 0.5) * width
        axes[0].bar(x + offset, part["auc"], width=width, color=color, edgecolor="black", linewidth=0.4, label=label_feature_set(feature_set))
        axes[1].bar(x + offset, part["support_recall_gap"] * 100, width=width, color=color, edgecolor="black", linewidth=0.4, label=label_feature_set(feature_set))
    axes[0].axhline(0.75, color="#555555", linestyle="--", linewidth=0.9)
    axes[0].set_ylabel("AUC")
    axes[0].set_ylim(0, 1.0)
    axes[0].set_title("Predictive performance by held-out module")
    axes[1].axhline(10, color="#555555", linestyle="--", linewidth=0.9)
    axes[1].set_ylabel("Top-10% support-recall gap (pp)")
    axes[1].set_xlabel("Held-out module")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(modules)
    axes[1].set_title("Intervention gap by held-out module")
    for ax in axes:
        ax.grid(axis="y", alpha=0.18)
    axes[0].legend(frameon=False)
    return save_figure(fig, "figure_03_lomo_boundary")


def save_figure(fig, name: str) -> list[Path]:
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    png = FIGURE_DIR / f"{name}.png"
    pdf = FIGURE_DIR / f"{name}.pdf"
    fig.tight_layout()
    fig.savefig(png)
    fig.savefig(pdf)
    plt.close(fig)
    return [png, pdf]


def build_inventory(table_paths: list[Path], figure_paths: list[Path]) -> None:
    table_rows = "\n".join(f"- `{path.relative_to(ROOT)}`" for path in table_paths)
    figure_rows = "\n".join(f"- `{path.relative_to(ROOT)}`" for path in figure_paths)
    DOC_PATH.parent.mkdir(parents=True, exist_ok=True)
    DOC_PATH.write_text(
        f"""# Table and Figure Inventory

## Purpose
Publication-ready assets generated from audited experiment outputs. These files should be used before writing the final report so each claim maps to a table or figure.

## Generated Tables
{table_rows}

## Generated Figures
{figure_rows}

## Submission Caption Files
- `reporting/table_captions.md`
- `reporting/figure_captions.md`

These files are produced by `scripts/build_submission_package.py` and checked by `scripts/check_submission_captions.py`. They translate this inventory into publication-facing reporting materials: table captions for individual table pages and a separate figure-caption list.

## Recommended Reporting Placement
| Asset | Placement | Claim Supported |
|---|---|---|
| Table 1 model performance | Results: predictive usability | HGB has enough predictive signal for a fairness audit; AUC is prerequisite evidence |
| Table 2 bootstrap support-recall gaps | Results: intervention consequences | Full and sensitive-removed top 5%/10% gaps have uncertainty support |
| Table 3 timing robustness | Results: timing sensitivity | Day-30 early-to-mid support triage is plausible, especially k=10%/20% |
| Table 4 leave-one-module-out boundary | Results or limitations | Cross-module deployment is mixed and requires monitoring |
| Table 5 proxy leakage | Discussion mechanism | Behaviour traces and other features can encode group position |
| Supplementary Table S1 highest-education denominators | Appendix or supplementary material | Denominators and selected counts for the main support-recall claim |
| Supplementary Table S2 leave-one-module-out timing-window boundary | Appendix or supplementary material | Cross-module timing evidence is mixed and should not be written as module-invariant |
| Supplementary Table S3 proxy feature-block mechanism | Appendix or supplementary material | Feature-block increments clarify proxy-leakage mechanism without making it the main claim |
| Supplementary Table S4 secondary intervention metrics | Appendix or supplementary material | False-alarm burden, resource share, and selected-rate uncertainty keep secondary operational signals auditable |
| Supplementary Table S5 metric mismatch | Appendix or supplementary material | Standard subgroup gaps and top-k support-recall gaps can lead to different practical conclusions |
| Supplementary Table S6 UCI protocol-transfer audit | Appendix or supplementary material | Second-dataset protocol-transfer, constrained-frontier, mechanism, and sensitivity evidence |
| Supplementary Table S7 capacity-sensitivity audit | Appendix or supplementary material | Top-k support-list scenarios are grounded as capacity settings, with constrained policy pass rates by capacity |
| Figure 1 bootstrap CI | Main Results figure | Uncertainty-aware prior-education support-recall gaps |
| Figure 2 window robustness | Main Results figure | Timing claim is not only a late-course artifact |
| Figure 3 leave-one-module-out boundary | Robustness/Limitations figure | Module-specific deployment boundary, especially GGG |

## Caption Drafts
**Figure 1.** Bootstrap intervals for highest-education support-recall gaps in top-k support lists. Error bars show 95% bootstrap intervals over the fixed student-group test set. The dashed line marks the 10 percentage-point practical threshold used in the evidence audit.

**Figure 2.** Early-window robustness for predictive usability and highest-education support-recall gaps. Lines show means across three student-group seeds; shaded bands show the min-max range across seeds. The dashed lines mark AUC 0.75 and 10 percentage points.

**Figure 3.** Leave-one-module-out robustness by held-out module. The upper panel shows AUC; the lower panel shows the top-10% highest-education support-recall gap. Dashed lines mark AUC 0.75 and 10 percentage points.

## Current Boundary Notes
- Do not use Table 5 or behaviour-only results as the central support-recall claim.
- Use Supplementary Table S3 as mechanism evidence only; do not convert proxy leakage into the central contribution.
- Use Supplementary Table S4 as secondary operational evidence; do not recast false-alarm burden as the strongest result unless its uncertainty support exceeds the support-recall evidence.
- Use Supplementary Table S5 to support the metric-mismatch argument; do not imply standard fairness metrics are irrelevant.
- Use Supplementary Table S6 as external protocol-transfer evidence; do not describe UCI as a direct replication of OULAD VLE/module mechanisms.
- Use Supplementary Table S7 to operationalise top-k support capacity; do not describe it as observed adviser capacity.
- Do not claim cross-module invariance; Figure 3 and Supplementary Table S2 document boundary evidence.
- Do not describe the model as causal or as explaining why students fail or withdraw.
""",
        encoding="utf-8",
    )


def main() -> None:
    ensure_project_dirs(ROOT)
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    configure_plots()

    table_paths: list[Path] = []
    for builder in [
        build_model_performance_table,
        build_bootstrap_gap_table,
        build_timing_table,
        build_lomo_table,
        build_proxy_table,
        build_highest_education_denominator_table,
        build_lomo_window_boundary_table,
        build_proxy_mechanism_table,
        build_secondary_intervention_metrics_table,
        build_metric_mismatch_table,
        build_uci_protocol_transfer_table,
        build_capacity_sensitivity_table,
    ]:
        _df, paths = builder()
        table_paths.extend(paths)

    figure_paths: list[Path] = []
    for builder in [figure_01_bootstrap_ci, figure_02_window_robustness, figure_03_lomo_boundary]:
        figure_paths.extend(builder())

    build_inventory(table_paths, figure_paths)
    print(f"Generated {len(table_paths)} table files, {len(figure_paths)} figure files, and {DOC_PATH.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
