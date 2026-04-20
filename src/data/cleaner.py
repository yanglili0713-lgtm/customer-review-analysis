from __future__ import annotations

import html
import re
from collections import Counter
from typing import Any

import pandas as pd


NEGATIVE_ID = 0
NEUTRAL_ID = 1
POSITIVE_ID = 2

SENTIMENT_TO_ID = {
    "negative": NEGATIVE_ID,
    "neutral": NEUTRAL_ID,
    "positive": POSITIVE_ID,
}

# Yelp original labels are 0~4
YELP_5_TO_3_MAP = {
    0: "negative",  # 1-star
    1: "negative",  # 2-star
    2: "neutral",   # 3-star
    3: "positive",  # 4-star
    4: "positive",  # 5-star
}

URL_RE = re.compile(r"(https?://\S+|www\.\S+)", re.IGNORECASE)
HTML_TAG_RE = re.compile(r"<[^>]+>")
MULTI_SPACE_RE = re.compile(r"\s+")
CONTROL_CHARS_RE = re.compile(r"[\x00-\x1f\x7f-\x9f]")


ISSUE_KEYWORDS = {
    "service": [
        "rude", "waiter", "staff", "service", "manager", "server",
        "attitude", "ignored", "unhelpful", "friendly", "cashier",
    ],
    "product_quality": [
        "cold", "stale", "dirty", "broken", "bad", "tasteless",
        "burnt", "quality", "damaged", "wrong item", "overcooked",
    ],
    "price": [
        "expensive", "price", "overpriced", "cost", "cheap",
        "value", "worth", "pricing",
    ],
    "environment": [
        "clean", "dirty", "noise", "noisy", "environment", "music",
        "crowded", "atmosphere", "smell", "table", "seat",
    ],
    "waiting_time": [
        "wait", "waiting", "slow", "queue", "line", "late",
        "delay", "delayed", "forever",
    ],
}


def clean_text(text: Any) -> str:
    if text is None:
        return ""

    text = str(text)
    text = html.unescape(text)
    text = HTML_TAG_RE.sub(" ", text)
    text = URL_RE.sub(" ", text)
    text = CONTROL_CHARS_RE.sub(" ", text)
    text = MULTI_SPACE_RE.sub(" ", text).strip()
    return text


def map_label_to_sentiment(label: Any) -> str:
    """
    Supports:
    - Yelp labels 0~4
    - star labels 1~5
    - already-normalized strings
    """
    if isinstance(label, str):
        label_norm = label.strip().lower()
        if label_norm in {"negative", "neutral", "positive"}:
            return label_norm
        if label_norm.isdigit():
            label = int(label_norm)
        else:
            raise ValueError(f"Unsupported string label: {label}")

    if isinstance(label, float) and label.is_integer():
        label = int(label)

    if isinstance(label, int):
        if label in YELP_5_TO_3_MAP:
            return YELP_5_TO_3_MAP[label]
        if label in {1, 2, 3, 4, 5}:
            if label <= 2:
                return "negative"
            if label == 3:
                return "neutral"
            return "positive"

    raise ValueError(f"Unsupported label value: {label}")


def infer_issue_category(text: str, sentiment_label: str) -> str:
    """
    Rule-based single-label issue attribution for negative reviews.
    """
    if sentiment_label != "negative":
        return "none"

    text_norm = text.lower()
    hit_counts: Counter[str] = Counter()

    for category, keywords in ISSUE_KEYWORDS.items():
        for kw in keywords:
            if kw in text_norm:
                hit_counts[category] += 1

    if not hit_counts:
        return "other_negative"

    return hit_counts.most_common(1)[0][0]


def build_processed_dataframe(
    df: pd.DataFrame,
    text_col: str = "text",
    label_col: str = "original_label",
    drop_duplicates: bool = True,
    min_text_len: int = 10,
) -> pd.DataFrame:
    required_cols = {text_col, label_col}
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    out = df.copy()

    out["raw_text"] = out[text_col].astype(str)
    out["text"] = out[text_col].apply(clean_text)

    out = out[out["text"].str.len() >= min_text_len].copy()

    if drop_duplicates:
        out = out.drop_duplicates(subset=["text"]).copy()

    out["sentiment_label"] = out[label_col].apply(map_label_to_sentiment)
    out["sentiment_id"] = out["sentiment_label"].map(SENTIMENT_TO_ID)

    out["text_len_chars"] = out["text"].str.len()
    out["text_len_words"] = out["text"].str.split().apply(len)

    out["issue_category"] = out.apply(
        lambda row: infer_issue_category(
            text=row["text"],
            sentiment_label=row["sentiment_label"],
        ),
        axis=1,
    )

    return out.reset_index(drop=True)


def summarize_label_distribution(
    df: pd.DataFrame,
    label_col: str = "sentiment_label",
) -> pd.DataFrame:
    counts = df[label_col].value_counts(dropna=False).reset_index()
    counts.columns = [label_col, "count"]
    counts["ratio"] = counts["count"] / counts["count"].sum()
    return counts