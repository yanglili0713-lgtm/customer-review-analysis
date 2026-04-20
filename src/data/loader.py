from __future__ import annotations

from pathlib import Path
from typing import Tuple

import pandas as pd
from datasets import load_dataset


def _standardize_review_df(df: pd.DataFrame, split_name: str) -> pd.DataFrame:
    """
    Expected incoming columns from Yelp:
    - text
    - label  (0~4)
    """
    required_cols = {"text", "label"}
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    out = df.copy()
    out = out.rename(columns={"label": "original_label"})
    out["split"] = split_name
    out["dataset_name"] = "Yelp/yelp_review_full"
    return out[["text", "original_label", "split", "dataset_name"]]


def load_yelp_review_full(
    train_limit: int | None = 20000,
    test_limit: int | None = 2000,
    seed: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Load Yelp review full dataset from Hugging Face datasets.

    Notes:
    - Original label is 0~4
    - We keep original_label and map later in cleaner.py
    """
    print("[INFO] Loading Yelp/yelp_review_full from Hugging Face...")

    train_ds = load_dataset("Yelp/yelp_review_full", split="train")
    test_ds = load_dataset("Yelp/yelp_review_full", split="test")

    train_ds = train_ds.shuffle(seed=seed)
    test_ds = test_ds.shuffle(seed=seed)

    if train_limit is not None:
        train_limit = min(train_limit, len(train_ds))
        train_ds = train_ds.select(range(train_limit))

    if test_limit is not None:
        test_limit = min(test_limit, len(test_ds))
        test_ds = test_ds.select(range(test_limit))

    train_df = train_ds.to_pandas()
    test_df = test_ds.to_pandas()

    train_df = _standardize_review_df(train_df, split_name="train")
    test_df = _standardize_review_df(test_df, split_name="test")

    return train_df, test_df


def load_local_csv(
    csv_path: str | Path,
    text_col: str = "text",
    label_col: str = "label",
) -> pd.DataFrame:
    """
    Optional local CSV loader for later use.
    The CSV must contain at least:
    - text_col
    - label_col
    """
    csv_path = Path(csv_path)
    if not csv_path.exists():
        raise FileNotFoundError(f"CSV not found: {csv_path}")

    df = pd.read_csv(csv_path)
    required_cols = {text_col, label_col}
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns in CSV: {missing}")

    out = df.copy()
    out = out.rename(
        columns={
            text_col: "text",
            label_col: "original_label",
        }
    )
    out["split"] = "raw_all"
    out["dataset_name"] = str(csv_path.name)

    return out[["text", "original_label", "split", "dataset_name"]]