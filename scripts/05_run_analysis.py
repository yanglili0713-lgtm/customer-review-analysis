from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import json

import pandas as pd

from src.analysis.plots import (
    build_prediction_summary_table,
    export_top_error_cases,
    plot_confusion_matrix_heatmap,
    plot_issue_distribution_for_negative,
    plot_sentiment_distribution,
)


SPLITS_DIR = Path("data/splits")
PRED_DIR = Path("outputs/predictions")
REPORTS_DIR = Path("outputs/reports")
FIGURES_DIR = Path("outputs/figures")


def load_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"CSV not found: {path}")
    return pd.read_csv(path)


def load_json(path: Path) -> dict:
    if not path.exists():
        raise FileNotFoundError(f"JSON not found: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def build_analysis_text(
    summary: dict,
    train_df: pd.DataFrame,
    valid_df: pd.DataFrame,
    test_df: pd.DataFrame,
) -> str:
    valid_metrics = summary["valid_metrics"]
    test_metrics = summary["test_metrics"]

    train_sent = train_df["sentiment_label"].value_counts().to_dict()
    valid_sent = valid_df["sentiment_label"].value_counts().to_dict()
    test_sent = test_df["sentiment_label"].value_counts().to_dict()

    neg_issue = (
        train_df[train_df["sentiment_label"] == "negative"]["issue_category"]
        .value_counts()
        .to_dict()
    )

    top_issue = max(neg_issue, key=neg_issue.get) if neg_issue else "N/A"

    text = f"""
顾客评论与体验问题归因分析 - 基线结果解读

1. 数据概况
- train: {len(train_df)}
- valid: {len(valid_df)}
- test: {len(test_df)}

2. 情感分布
- train: {train_sent}
- valid: {valid_sent}
- test: {test_sent}

3. 基线模型表现（TF-IDF + Logistic Regression）
- valid accuracy: {valid_metrics['accuracy']}
- valid macro_f1: {valid_metrics['macro_f1']}
- test accuracy: {test_metrics['accuracy']}
- test macro_f1: {test_metrics['macro_f1']}

4. 结果解读
- 模型在 negative / positive 两类上的表现明显高于 neutral，这说明中性评论边界更模糊，容易被正负类吸收。
- 测试集 accuracy 达到 {test_metrics['accuracy']}，macro_f1 达到 {test_metrics['macro_f1']}，说明作为基线模型已经具备稳定的三分类能力。
- 当前规则归因结果显示，负面评论中出现最多的问题类别为：{top_issue}。

5. 后续改进方向
- 可进一步引入更强的文本表示模型，如 BERT / DistilBERT。
- 可将问题归因从规则匹配升级为监督分类或多标签分类。
- 可增加误判样本分析，重点观察 neutral 被误分为 positive/negative 的文本模式。
""".strip()

    return text


def main() -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    train_df = load_csv(SPLITS_DIR / "train.csv")
    valid_df = load_csv(SPLITS_DIR / "valid.csv")
    test_df = load_csv(SPLITS_DIR / "test.csv")

    valid_pred_df = load_csv(PRED_DIR / "valid_predictions.csv")
    test_pred_df = load_csv(PRED_DIR / "test_predictions.csv")

    summary = load_json(REPORTS_DIR / "baseline_lr_summary.json")

    # 1) sentiment distribution
    plot_sentiment_distribution(
        train_df,
        FIGURES_DIR / "train_sentiment_distribution.png",
        label_col="sentiment_label",
        title="Train Sentiment Distribution",
    )
    plot_sentiment_distribution(
        valid_df,
        FIGURES_DIR / "valid_sentiment_distribution.png",
        label_col="sentiment_label",
        title="Valid Sentiment Distribution",
    )
    plot_sentiment_distribution(
        test_df,
        FIGURES_DIR / "test_sentiment_distribution.png",
        label_col="sentiment_label",
        title="Test Sentiment Distribution",
    )

    # 2) issue distribution on negative reviews
    plot_issue_distribution_for_negative(
        train_df,
        FIGURES_DIR / "train_negative_issue_distribution.png",
        sentiment_col="sentiment_label",
        issue_col="issue_category",
        title="Train Negative Review Issue Distribution",
    )

    # 3) confusion matrix
    labels = ["negative", "neutral", "positive"]

    plot_confusion_matrix_heatmap(
        summary["valid_metrics"]["confusion_matrix"],
        labels=labels,
        output_path=FIGURES_DIR / "valid_confusion_matrix.png",
        title="Valid Confusion Matrix",
    )
    plot_confusion_matrix_heatmap(
        summary["test_metrics"]["confusion_matrix"],
        labels=labels,
        output_path=FIGURES_DIR / "test_confusion_matrix.png",
        title="Test Confusion Matrix",
    )

    # 4) error cases
    valid_err = export_top_error_cases(
        valid_pred_df,
        REPORTS_DIR / "valid_error_cases.csv",
        true_col="sentiment_label",
        pred_col="pred_sentiment_label",
        text_col="text",
        max_rows=100,
    )
    test_err = export_top_error_cases(
        test_pred_df,
        REPORTS_DIR / "test_error_cases.csv",
        true_col="sentiment_label",
        pred_col="pred_sentiment_label",
        text_col="text",
        max_rows=100,
    )

    # 5) summary table
    summary_table = build_prediction_summary_table(summary)
    summary_table.to_csv(
        REPORTS_DIR / "baseline_metrics_table.csv",
        index=False,
        encoding="utf-8-sig",
    )

    # 6) analysis text
    analysis_text = build_analysis_text(
        summary=summary,
        train_df=train_df,
        valid_df=valid_df,
        test_df=test_df,
    )
    write_text(REPORTS_DIR / "baseline_analysis.txt", analysis_text)

    print("[DONE] analysis finished")
    print("[FILES]")
    print(f" - {FIGURES_DIR / 'train_sentiment_distribution.png'}")
    print(f" - {FIGURES_DIR / 'valid_sentiment_distribution.png'}")
    print(f" - {FIGURES_DIR / 'test_sentiment_distribution.png'}")
    print(f" - {FIGURES_DIR / 'train_negative_issue_distribution.png'}")
    print(f" - {FIGURES_DIR / 'valid_confusion_matrix.png'}")
    print(f" - {FIGURES_DIR / 'test_confusion_matrix.png'}")
    print(f" - {REPORTS_DIR / 'valid_error_cases.csv'}")
    print(f" - {REPORTS_DIR / 'test_error_cases.csv'}")
    print(f" - {REPORTS_DIR / 'baseline_metrics_table.csv'}")
    print(f" - {REPORTS_DIR / 'baseline_analysis.txt'}")

    print("\n[ANALYSIS TEXT]")
    print(analysis_text)

    print("\n[ERROR CASE COUNTS]")
    print(f"valid errors: {len(valid_err)}")
    print(f"test errors : {len(test_err)}")


if __name__ == "__main__":
    main()