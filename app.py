from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

from src.models.deberta_classifier import DebertaSentimentClassifier
from src.attribution.llm_attributor import LLMAttributor


REPORTS_DIR = Path("outputs/reports")
PRED_DIR = Path("outputs/predictions")
MODEL_DIR = Path("outputs/models/deberta_sentiment")


LABEL2ZH = {
    "negative": "负向",
    "neutral": "中性",
    "positive": "正向",
}
ISSUE2ZH = {
    "service": "服务体验",
    "product_quality": "商品质量",
    "price": "价格感知",
    "environment": "环境体验",
    "waiting_time": "等待时间",
    "other_negative": "其他负面问题",
}


def clean_text(text: str) -> str:
    return " ".join(text.strip().split())


def suggestion_by_category(category: str) -> str:
    mapping = {
        "service": "建议复查门店服务 SOP，并在高峰时段增加引导与收银支持。",
        "product_quality": "建议复查商品质检与出品一致性，重点排查冷链、保质期和出餐流程。",
        "price": "建议复查价格标签、活动说明与促销话术，避免顾客预期落差。",
        "environment": "建议重点检查卫生、噪音、座位与排队区域管理。",
        "waiting_time": "建议复查高峰时段排班与取餐流程，必要时增加窗口或引导人员。",
        "other_negative": "建议人工复核该评论，确认是否存在未覆盖的新问题模式。",
    }
    return mapping.get(category, "建议人工复核该评论。")


@st.cache_resource
def load_classifier() -> DebertaSentimentClassifier:
    return DebertaSentimentClassifier(model_dir=MODEL_DIR)


@st.cache_resource
def load_attributor() -> LLMAttributor:
    return LLMAttributor()


@st.cache_data
def load_summary() -> dict[str, Any]:
    path = REPORTS_DIR / "deberta_summary.json"
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


@st.cache_data
def load_example_predictions() -> pd.DataFrame:
    path = PRED_DIR / "test_predictions_deberta.csv"
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path)


st.set_page_config(
    page_title="顾客评论情感分析与问题归因系统",
    page_icon="🧾",
    layout="wide",
)


def main() -> None:
    st.title("🧾 顾客评论情感分析与问题归因系统")
    st.caption("DeBERTa-v3 主线分类 + LLM 归因 + 处理建议")

    if not MODEL_DIR.exists():
        st.error("未检测到已训练好的 DeBERTa 模型。请先运行 scripts/train_deberta.py")
        st.stop()

    summary = load_summary()

    with st.sidebar:
        st.header("项目说明")
        st.write("主模型：DeBERTa-v3 微调三分类")
        st.write("负面评论：支持 LLM 归因与处理建议")
        st.write("当前定位：现代主线 + 传统 baseline 作为对照")

        if summary:
            st.markdown("---")
            st.subheader("当前主线指标")
            test_metrics = summary.get("test_metrics", {})
            st.write(f"Accuracy: {test_metrics.get('eval_accuracy', 'N/A')}")
            st.write(f"Macro-F1: {test_metrics.get('eval_macro_f1', 'N/A')}")
            st.write(f"Weighted-F1: {test_metrics.get('eval_weighted_f1', 'N/A')}")

    sample_texts = [
        "The staff was rude and the service was painfully slow.",
        "The food was okay, nothing special, but not bad either.",
        "Amazing place, friendly staff, and the drinks were delicious.",
        "Too expensive for such a small portion, and I waited forever.",
        "The store was dirty and the cashier ignored us.",
    ]

    selected_sample = st.selectbox("选择一条示例评论", [""] + sample_texts)

    review_text = st.text_area(
        "请输入一条顾客评论（建议英文）",
        value=selected_sample,
        height=180,
        placeholder="Example: The service was slow and the cashier was rude.",
    )

    if st.button("开始分析", type="primary", width="stretch"):
        if not review_text.strip():
            st.warning("请输入评论后再分析。")
            st.stop()

        try:
            clf = load_classifier()
            attributor = load_attributor()

            cleaned = clean_text(review_text)
            pred = clf.predict_one(cleaned)

            col1, col2 = st.columns([2, 1])

            with col1:
                st.subheader("分类结果")
                st.write(f"**情感类别：** {LABEL2ZH[pred['pred_label']]} (`{pred['pred_label']}`)")
                st.write(f"**模型置信度：** {pred['pred_confidence']:.4f}")

                st.subheader("清洗后的文本")
                st.write(cleaned)

            with col2:
                st.subheader("概率分布")
                prob_df = pd.DataFrame(
                    {
                        "类别": ["negative", "neutral", "positive"],
                        "概率": [
                            round(pred["prob_negative"], 4),
                            round(pred["prob_neutral"], 4),
                            round(pred["prob_positive"], 4),
                        ],
                    }
                )
                st.table(prob_df)

            if pred["pred_label"] == "negative":
                st.markdown("---")
                st.subheader("LLM 归因结果")
                attr = attributor.attribute(cleaned)
                st.write(
                    {
                        "category": attr.get("category"),
                        "category_zh": ISSUE2ZH.get(attr.get("category", ""), attr.get("category", "")),
                        "reason": attr.get("reason"),
                        "source": attr.get("source"),
                    }
                )

                st.subheader("处理建议")
                st.info(suggestion_by_category(attr.get("category", "other_negative")))

            st.markdown("---")
            st.subheader("导出结果")
            export_payload = {
                "input_text": review_text,
                "cleaned_text": cleaned,
                "pred_label": pred["pred_label"],
                "pred_label_zh": LABEL2ZH[pred["pred_label"]],
                "prob_negative": pred["prob_negative"],
                "prob_neutral": pred["prob_neutral"],
                "prob_positive": pred["prob_positive"],
                "pred_confidence": pred["pred_confidence"],
            }
            st.download_button(
                label="下载分析结果 JSON",
                data=json.dumps(export_payload, ensure_ascii=False, indent=2),
                file_name="customer_review_analysis.json",
                mime="application/json",
                width="stretch",
            )

        except Exception as e:
            st.error("运行失败")
            st.exception(e)

    st.markdown("---")
    st.subheader("测试集样例预览")
    df = load_example_predictions()
    if not df.empty:
        show_cols = [c for c in ["text", "sentiment_label", "pred_sentiment_label", "pred_confidence"] if c in df.columns]
        st.dataframe(df[show_cols].head(20), width="stretch")
    else:
        st.info("尚未检测到 `outputs/predictions/test_predictions_deberta.csv`。")


if __name__ == "__main__":
    main()