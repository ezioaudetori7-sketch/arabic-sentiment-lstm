"""Loading the HARD hotel-review corpus and splitting it reproducibly.

``data/hard_balanced.parquet`` holds 105,698 Arabic hotel reviews, exactly
52,849 positive and 52,849 negative, with the columns ``text``, ``label``
(0 = negative, 1 = positive) and ``rating`` (1, 2, 4 or 5 stars). Reviews rated
3 stars were excluded upstream, so the task is strictly binary.

The corpus has no official train/test split, so ``split_dataset`` makes one:
80 / 10 / 10, stratified, from a fixed seed. Duplicate reviews are removed
before splitting, so no review can appear on both sides.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from .text import normalize_arabic

ROOT = Path(__file__).resolve().parents[1]
DATA_FILE = ROOT / "data" / "hard_balanced.parquet"
LABELS = {0: "negative", 1: "positive"}


def load_dataset(normalize: bool = True, dedupe: bool = True) -> pd.DataFrame:
    """The full corpus, de-duplicated, with normalised text."""
    df = pd.read_parquet(DATA_FILE)[["text", "label"]].copy()
    df["text"] = df["text"].astype(str).str.strip()
    df["label"] = df["label"].astype(int)
    df = df[df["text"].str.len() > 0]
    if normalize:
        df["text"] = df["text"].map(normalize_arabic)
        df = df[df["text"].str.len() > 0]
    if dedupe:
        df = df.drop_duplicates(subset=["text", "label"])
        conflicting = df.groupby("text")["label"].nunique()
        conflicting = set(conflicting[conflicting > 1].index)
        df = df[~df["text"].isin(conflicting)]
    return df.reset_index(drop=True)


def split_dataset(
    df: pd.DataFrame, seed: int = 42, val_size: float = 0.1, test_size: float = 0.1
) -> dict[str, pd.DataFrame]:
    """Stratified 80 / 10 / 10 split that every script in this repo shares."""
    train_val, test = train_test_split(
        df, test_size=test_size, stratify=df["label"], random_state=seed
    )
    val_fraction = val_size / (1.0 - test_size)
    train, val = train_test_split(
        train_val, test_size=val_fraction, stratify=train_val["label"], random_state=seed
    )
    return {
        "train": train.reset_index(drop=True),
        "val": val.reset_index(drop=True),
        "test": test.reset_index(drop=True),
    }
