"""Train-only rare category handling for categorical IDS features."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import pandas as pd

MISSING_CATEGORY = "__MISSING__"
RARE_CATEGORY = "__RARE__"


@dataclass(frozen=True)
class RareCategoryFit:
    """Rare category sets learned from the ``train_model`` split only."""

    threshold: int
    rare_sets: dict[str, tuple[str, ...]]
    vocabularies: dict[str, tuple[str, ...]]


def normalize_categorical_frame(
    frame: pd.DataFrame,
    categorical_columns: tuple[str, ...],
) -> pd.DataFrame:
    """Return categorical columns with missing values replaced by a sentinel."""
    out = pd.DataFrame(index=frame.index)
    for col in categorical_columns:
        if col not in frame.columns:
            msg = f"Missing categorical column: {col}"
            raise KeyError(msg)
        values = frame[col].astype("string").fillna(MISSING_CATEGORY)
        out[col] = values.astype(object)
    return out


def fit_rare_categories(
    train_model: pd.DataFrame,
    categorical_columns: tuple[str, ...],
    *,
    threshold: int,
) -> RareCategoryFit:
    """
    Learn per-column rare sets from ``train_model`` only.

    Categories with count strictly below ``threshold`` are rare.  The explicit
    missing sentinel remains a distinct category so missingness is not hidden in
    the rare bucket.
    """
    if threshold < 1:
        msg = "Rare category threshold must be a positive integer"
        raise ValueError(msg)

    normalized = normalize_categorical_frame(train_model, categorical_columns)
    rare_sets: dict[str, tuple[str, ...]] = {}
    vocabularies: dict[str, tuple[str, ...]] = {}

    for col in categorical_columns:
        counts = normalized[col].value_counts(dropna=False)
        rare = tuple(
            sorted(
                str(category)
                for category, count in counts.items()
                if int(count) < threshold and str(category) != MISSING_CATEGORY
            )
        )
        rare_lookup = set(rare)
        replaced = normalized[col].map(
            lambda value: RARE_CATEGORY if str(value) in rare_lookup else str(value)
        )
        rare_sets[col] = rare
        vocabularies[col] = tuple(sorted(pd.unique(replaced).astype(str)))

    return RareCategoryFit(
        threshold=threshold,
        rare_sets=rare_sets,
        vocabularies=vocabularies,
    )


def apply_rare_categories(
    frame: pd.DataFrame,
    categorical_columns: tuple[str, ...],
    rare_sets: Mapping[str, tuple[str, ...]],
) -> pd.DataFrame:
    """
    Replace only train-derived rare values.

    Values never observed during fitting are left untouched so
    ``OneHotEncoder(handle_unknown='ignore')`` encodes them as all-zero.
    """
    normalized = normalize_categorical_frame(frame, categorical_columns)
    out = pd.DataFrame(index=frame.index)
    for col in categorical_columns:
        rare_lookup = set(rare_sets.get(col, ()))
        out[col] = normalized[col].map(
            lambda value: RARE_CATEGORY if str(value) in rare_lookup else str(value)
        )
    return out

