from __future__ import annotations

from pathlib import Path
from typing import Iterable

import matplotlib.pyplot as plt
import pandas as pd


def _ensure_parent(path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def plot_sentiment_distribution(
    df: pd.DataFrame,
    output_path: str | Path,
    label_col: str = "sentiment_label",
    title: str = "Sentiment Distribution",
) -> None:
    if label_col not in df.columns:
        raise ValueError(f"Missing column: {label_col}")

    counts = df[label_col].value_counts().sort_index()
    output_path = _ensure_parent(output_path)

    plt.figure(figsize=(8, 5))
    counts.plot(kind="bar")
    plt.title(title)
    plt.xlabel("Sentiment")
    plt.ylabel("Count")
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()


def plot_issue_distribution_for_negative(
    df: pd.DataFrame,
    output_path: str | Path,
    sentiment_col: str = "sentiment_label",
    issue_col: str = "issue_category",
    title: str = "Negative Review Issue Distribution",
) -> None:
    if sentiment_col not in df.columns:
        raise ValueError(f"Missing column: {sentiment_col}")
    if issue_col not in df.columns:
        raise ValueError(f"Missing column: {issue_col}")

    neg_df = df[df[sentiment_col] == "negative"].copy()
    counts = neg_df[issue_col].value_counts()

    output_path = _ensure_parent(output_path)

    plt.figure(figsize=(9, 5))
    counts.plot(kind="bar")
    plt.title(title)
    plt.xlabel("Issue Category")
    plt.ylabel("Count")
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()


def plot_confusion_matrix_heatmap(
    cm: list[list[int]],
    labels: list[str],
    output_path: str | Path,
    title: str = "Confusion Matrix",
) -> None:
    output_path = _ensure_parent(output_path)

    plt.figure(figsize=(6, 5))
    plt.imshow(cm, interpolation="nearest")
    plt.title(title)
    plt.colorbar()
    tick_marks = range(len(labels))
    plt.xticks(tick_marks, labels, rotation=45)
    plt.yticks(tick_marks, labels)

    for i in range(len(cm)):
        for j in range(len(cm[i])):
            plt.text(j, i, str(cm[i][j]), ha="center", va="center")

    plt.ylabel("True Label")
    plt.xlabel("Predicted Label")
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()


def export_top_error_cases(
    df_pred: pd.DataFrame,
    output_path: str | Path,
    true_col: str = "sentiment_label",
    pred_col: str = "pred_sentiment_label",
    text_col: str = "text",
    max_rows: int = 100,
) -> pd.DataFrame:
    required = {true_col, pred_col, text_col}
    missing = required - set(df_pred.columns)
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    err_df = df_pred[df_pred[true_col] != df_pred[pred_col]].copy()

    if "text_len_chars" in err_df.columns:
        err_df = err_df.sort_values("text_len_chars", ascending=False)

    err_df = err_df.head(max_rows).reset_index(drop=True)

    output_path = _ensure_parent(output_path)
    err_df.to_csv(output_path, index=False, encoding="utf-8-sig")
    return err_df


def build_prediction_summary_table(
    summary_json: dict,
) -> pd.DataFrame:
    rows = []

    for split_name in ["valid_metrics", "test_metrics"]:
        split_metrics = summary_json.get(split_name, {})
        rows.append(
            {
                "split": split_name.replace("_metrics", ""),
                "accuracy": split_metrics.get("accuracy"),
                "macro_f1": split_metrics.get("macro_f1"),
                "weighted_f1": split_metrics.get("weighted_f1"),
            }
        )

    return pd.DataFrame(rows)