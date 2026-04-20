from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer


@dataclass
class TfidfFeatureBundle:
    vectorizer: TfidfVectorizer
    X_train: any
    X_valid: any
    X_test: any


def build_tfidf_vectorizer(
    max_features: int = 30000,
    ngram_range: tuple[int, int] = (1, 2),
    min_df: int = 2,
    max_df: float = 0.95,
    sublinear_tf: bool = True,
) -> TfidfVectorizer:
    return TfidfVectorizer(
        lowercase=True,
        strip_accents=None,
        analyzer="word",
        ngram_range=ngram_range,
        max_features=max_features,
        min_df=min_df,
        max_df=max_df,
        sublinear_tf=sublinear_tf,
    )


def fit_transform_splits(
    train_df: pd.DataFrame,
    valid_df: pd.DataFrame,
    test_df: pd.DataFrame,
    text_col: str = "text",
    max_features: int = 30000,
    ngram_range: tuple[int, int] = (1, 2),
    min_df: int = 2,
    max_df: float = 0.95,
    sublinear_tf: bool = True,
) -> TfidfFeatureBundle:
    if text_col not in train_df.columns:
        raise ValueError(f"Missing text column in train_df: {text_col}")
    if text_col not in valid_df.columns:
        raise ValueError(f"Missing text column in valid_df: {text_col}")
    if text_col not in test_df.columns:
        raise ValueError(f"Missing text column in test_df: {text_col}")

    vectorizer = build_tfidf_vectorizer(
        max_features=max_features,
        ngram_range=ngram_range,
        min_df=min_df,
        max_df=max_df,
        sublinear_tf=sublinear_tf,
    )

    X_train = vectorizer.fit_transform(train_df[text_col].astype(str))
    X_valid = vectorizer.transform(valid_df[text_col].astype(str))
    X_test = vectorizer.transform(test_df[text_col].astype(str))

    return TfidfFeatureBundle(
        vectorizer=vectorizer,
        X_train=X_train,
        X_valid=X_valid,
        X_test=X_test,
    )