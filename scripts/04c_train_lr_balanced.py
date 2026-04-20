from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import argparse
import json

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, f1_score, accuracy_score, confusion_matrix

from src.features.tfidf_features import fit_transform_splits


SPLITS_DIR = Path("data/splits")
MODELS_DIR = Path("outputs/models")
PRED_DIR = Path("outputs/predictions")
REPORTS_DIR = Path("outputs/reports")

ID2LABEL = {
    0: "negative",
    1: "neutral",
    2: "positive",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train balanced LR + neutral threshold tuning.")
    parser.add_argument("--max_features", type=int, default=30000)
    parser.add_argument("--ngram_max", type=int, default=2)
    parser.add_argument("--min_df", type=int, default=2)
    parser.add_argument("--max_df", type=float, default=0.95)
    parser.add_argument("--max_iter", type=int, default=1000)
    parser.add_argument("--C", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def load_split(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Split file not found: {path}")
    return pd.read_csv(path)


def evaluate_with_probs(y_true, probs, neutral_margin: float = 0.0):
    """
    probs shape: [N, 3]
    class order: 0 negative, 1 neutral, 2 positive

    neutral_margin:
      if neutral prob is close enough to max prob, force neutral.
    """
    preds = []
    for p in probs:
        top_idx = int(np.argmax(p))
        neutral_prob = p[1]
        max_prob = p[top_idx]

        if neutral_prob + neutral_margin >= max_prob:
            preds.append(1)
        else:
            preds.append(top_idx)

    acc = accuracy_score(y_true, preds)
    macro_f1 = f1_score(y_true, preds, average="macro")
    cm = confusion_matrix(y_true, preds, labels=[0, 1, 2]).tolist()
    report_text = classification_report(
        y_true, preds,
        labels=[0, 1, 2],
        target_names=["negative", "neutral", "positive"],
        zero_division=0,
    )
    return preds, acc, macro_f1, cm, report_text


def main() -> None:
    args = parse_args()

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    PRED_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    train_df = load_split(SPLITS_DIR / "train.csv")
    valid_df = load_split(SPLITS_DIR / "valid.csv")
    test_df = load_split(SPLITS_DIR / "test.csv")

    features = fit_transform_splits(
        train_df=train_df,
        valid_df=valid_df,
        test_df=test_df,
        text_col="text",
        max_features=args.max_features,
        ngram_range=(1, args.ngram_max),
        min_df=args.min_df,
        max_df=args.max_df,
        sublinear_tf=True,
    )

    y_train = train_df["sentiment_id"].astype(int).tolist()
    y_valid = valid_df["sentiment_id"].astype(int).tolist()
    y_test = test_df["sentiment_id"].astype(int).tolist()

    model = LogisticRegression(
        max_iter=args.max_iter,
        C=args.C,
        random_state=args.seed,
        class_weight="balanced",
    )
    model.fit(features.X_train, y_train)

    valid_probs = model.predict_proba(features.X_valid)
    test_probs = model.predict_proba(features.X_test)

    best_margin = 0.0
    best_valid_macro_f1 = -1.0
    best_valid_preds = None

    for margin in [0.00, 0.02, 0.04, 0.06, 0.08, 0.10]:
        preds, acc, macro_f1, cm, _ = evaluate_with_probs(y_valid, valid_probs, neutral_margin=margin)
        if macro_f1 > best_valid_macro_f1:
            best_valid_macro_f1 = macro_f1
            best_margin = margin
            best_valid_preds = preds

    valid_preds, valid_acc, valid_macro_f1, valid_cm, valid_report = evaluate_with_probs(
        y_valid, valid_probs, neutral_margin=best_margin
    )
    test_preds, test_acc, test_macro_f1, test_cm, test_report = evaluate_with_probs(
        y_test, test_probs, neutral_margin=best_margin
    )

    print(f"[BEST] neutral_margin on valid = {best_margin}")
    print("\n[VALID REPORT]")
    print(valid_report)
    print("\n[TEST REPORT]")
    print(test_report)

    valid_out = valid_df.copy()
    valid_out["pred_sentiment_id"] = valid_preds
    valid_out["pred_sentiment_label"] = valid_out["pred_sentiment_id"].map(ID2LABEL)
    valid_out.to_csv(PRED_DIR / "valid_predictions_lr_balanced.csv", index=False, encoding="utf-8-sig")

    test_out = test_df.copy()
    test_out["pred_sentiment_id"] = test_preds
    test_out["pred_sentiment_label"] = test_out["pred_sentiment_id"].map(ID2LABEL)
    test_out.to_csv(PRED_DIR / "test_predictions_lr_balanced.csv", index=False, encoding="utf-8-sig")

    joblib.dump(model, MODELS_DIR / "baseline_lr_balanced.joblib")
    joblib.dump(features.vectorizer, MODELS_DIR / "tfidf_vectorizer_lr_balanced.joblib")

    summary = {
        "model_name": "tfidf_logistic_regression_balanced",
        "best_neutral_margin": best_margin,
        "valid_accuracy": round(valid_acc, 4),
        "valid_macro_f1": round(valid_macro_f1, 4),
        "test_accuracy": round(test_acc, 4),
        "test_macro_f1": round(test_macro_f1, 4),
        "valid_confusion_matrix": valid_cm,
        "test_confusion_matrix": test_cm,
    }

    summary_path = REPORTS_DIR / "baseline_lr_balanced_summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n[DONE] balanced LR finished")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()