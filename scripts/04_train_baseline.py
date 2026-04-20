from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import argparse
import json

import joblib
import pandas as pd

from src.features.tfidf_features import fit_transform_splits
from src.models.baseline_lr import ID2LABEL, evaluate_classifier, train_logistic_regression


SPLITS_DIR = Path("data/splits")
MODELS_DIR = Path("outputs/models")
PRED_DIR = Path("outputs/predictions")
REPORTS_DIR = Path("outputs/reports")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train TF-IDF + Logistic Regression baseline.")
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


def save_predictions(
    df: pd.DataFrame,
    y_pred: list[int],
    path: Path,
) -> None:
    out = df.copy()
    out["pred_sentiment_id"] = y_pred
    out["pred_sentiment_label"] = out["pred_sentiment_id"].map(ID2LABEL)
    path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(path, index=False, encoding="utf-8-sig")


def main() -> None:
    args = parse_args()

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    PRED_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    train_path = SPLITS_DIR / "train.csv"
    valid_path = SPLITS_DIR / "valid.csv"
    test_path = SPLITS_DIR / "test.csv"

    train_df = load_split(train_path)
    valid_df = load_split(valid_path)
    test_df = load_split(test_path)

    print(f"[INFO] train size: {len(train_df)}")
    print(f"[INFO] valid size: {len(valid_df)}")
    print(f"[INFO] test size : {len(test_df)}")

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

    print(f"[INFO] X_train shape: {features.X_train.shape}")
    print(f"[INFO] X_valid shape: {features.X_valid.shape}")
    print(f"[INFO] X_test shape : {features.X_test.shape}")

    y_train = train_df["sentiment_id"].astype(int).tolist()
    y_valid = valid_df["sentiment_id"].astype(int).tolist()
    y_test = test_df["sentiment_id"].astype(int).tolist()

    model = train_logistic_regression(
        X_train=features.X_train,
        y_train=y_train,
        max_iter=args.max_iter,
        C=args.C,
        random_state=args.seed,
    )

    valid_result = evaluate_classifier(
        model=model,
        X=features.X_valid,
        y_true=y_valid,
        split_name="valid",
    )
    test_result = evaluate_classifier(
        model=model,
        X=features.X_test,
        y_true=y_test,
        split_name="test",
    )

    print("\n[VALID REPORT]")
    print(valid_result.classification_report_text)

    print("\n[TEST REPORT]")
    print(test_result.classification_report_text)

    model_path = MODELS_DIR / "baseline_lr.joblib"
    vectorizer_path = MODELS_DIR / "tfidf_vectorizer.joblib"

    joblib.dump(model, model_path)
    joblib.dump(features.vectorizer, vectorizer_path)

    save_predictions(valid_df, valid_result.y_pred, PRED_DIR / "valid_predictions.csv")
    save_predictions(test_df, test_result.y_pred, PRED_DIR / "test_predictions.csv")

    summary = {
        "model_name": "tfidf_logistic_regression",
        "params": {
            "max_features": args.max_features,
            "ngram_range": [1, args.ngram_max],
            "min_df": args.min_df,
            "max_df": args.max_df,
            "max_iter": args.max_iter,
            "C": args.C,
            "seed": args.seed,
        },
        "train_size": len(train_df),
        "valid_size": len(valid_df),
        "test_size": len(test_df),
        "feature_dim": int(features.X_train.shape[1]),
        "valid_metrics": {
            "accuracy": round(valid_result.accuracy, 4),
            "macro_f1": round(valid_result.macro_f1, 4),
            "weighted_f1": round(valid_result.weighted_f1, 4),
            "per_class_metrics": valid_result.per_class_metrics,
            "confusion_matrix": valid_result.confusion_matrix,
        },
        "test_metrics": {
            "accuracy": round(test_result.accuracy, 4),
            "macro_f1": round(test_result.macro_f1, 4),
            "weighted_f1": round(test_result.weighted_f1, 4),
            "per_class_metrics": test_result.per_class_metrics,
            "confusion_matrix": test_result.confusion_matrix,
        },
    }

    summary_path = REPORTS_DIR / "baseline_lr_summary.json"
    summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print("\n[DONE] baseline training finished")
    print("[FILES]")
    print(f" - {model_path}")
    print(f" - {vectorizer_path}")
    print(f" - {PRED_DIR / 'valid_predictions.csv'}")
    print(f" - {PRED_DIR / 'test_predictions.csv'}")
    print(f" - {summary_path}")

    print("\n[SUMMARY]")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()