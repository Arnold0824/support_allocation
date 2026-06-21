"""Small plotting helpers for experiment scripts."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def save_barplot(
    df: pd.DataFrame,
    x: str,
    y: str,
    path: str | Path,
    title: str,
    hue: str | None = None,
    rotation: int = 35,
) -> None:
    """Save a compact bar plot without requiring seaborn."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(10, 5))
    if hue is None:
        ax.bar(df[x].astype(str), df[y])
    else:
        pivot = df.pivot(index=x, columns=hue, values=y)
        pivot.plot(kind="bar", ax=ax)
    ax.set_title(title)
    ax.set_ylabel(y)
    ax.tick_params(axis="x", labelrotation=rotation)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)
