"""Train/test split helpers with leakage guards."""

from __future__ import annotations

from typing import Iterable, Iterator, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit, train_test_split


IndexPair = Tuple[np.ndarray, np.ndarray]


def student_group_split(
    df: pd.DataFrame,
    test_size: float = 0.3,
    seed: int = 42,
    student_col: str = "id_student",
) -> IndexPair:
    """Split rows while keeping each student entirely in train or test."""
    if student_col not in df.columns:
        raise KeyError(f"Missing student column: {student_col}")
    splitter = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
    train_pos, test_pos = next(splitter.split(df, groups=df[student_col]))
    return df.index.to_numpy()[train_pos], df.index.to_numpy()[test_pos]


def random_row_split(df: pd.DataFrame, test_size: float = 0.3, seed: int = 42) -> IndexPair:
    """Random row split for comparability with simple baselines."""
    train_idx, test_idx = train_test_split(df.index.to_numpy(), test_size=test_size, random_state=seed)
    return np.asarray(train_idx), np.asarray(test_idx)


def temporal_presentation_split(
    df: pd.DataFrame,
    test_presentations: Iterable[str] | None = None,
    presentation_col: str = "code_presentation",
) -> IndexPair:
    """Use later presentations as test rows to mimic future-cohort deployment."""
    if presentation_col not in df.columns:
        raise KeyError(f"Missing presentation column: {presentation_col}")
    if test_presentations is None:
        ordered = sorted(df[presentation_col].dropna().unique())
        if not ordered:
            raise ValueError("No presentations available for temporal split")
        test_presentations = [ordered[-1]]
    test_values = set(test_presentations)
    test_mask = df[presentation_col].isin(test_values)
    train_idx = df.index[~test_mask].to_numpy()
    test_idx = df.index[test_mask].to_numpy()
    if len(train_idx) == 0 or len(test_idx) == 0:
        raise ValueError("Temporal split produced an empty train or test partition")
    return train_idx, test_idx


def leave_one_module_out_splits(
    df: pd.DataFrame,
    module_col: str = "code_module",
) -> Iterator[tuple[str, np.ndarray, np.ndarray]]:
    """Yield one deployment-style split per module."""
    if module_col not in df.columns:
        raise KeyError(f"Missing module column: {module_col}")
    for module in sorted(df[module_col].dropna().unique()):
        test_mask = df[module_col] == module
        train_idx = df.index[~test_mask].to_numpy()
        test_idx = df.index[test_mask].to_numpy()
        if len(train_idx) and len(test_idx):
            yield str(module), train_idx, test_idx
