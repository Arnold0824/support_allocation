"""Experiment registry helpers."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path


REGISTRY_HEADER = """# Experiment Registry

| Date | Experiment ID | Analysis Stage | Status | Contribution Signal | Outputs | Notes |
|---|---|---|---|---|---|---|
"""


def append_registry(
    path: str | Path,
    experiment_id: str,
    analysis_stage: str,
    status: str,
    contribution_signal: str,
    outputs: list[str],
    notes: str,
) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        path.write_text(REGISTRY_HEADER, encoding="utf-8")
    date = datetime.now().strftime("%Y-%m-%d %H:%M")
    output_text = "<br>".join(outputs)
    safe_notes = notes.replace("\n", " ")
    line = f"| {date} | {experiment_id} | {analysis_stage} | {status} | {contribution_signal} | {output_text} | {safe_notes} |\n"
    with path.open("a", encoding="utf-8") as fh:
        fh.write(line)
