from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import argparse
import json

import pandas as pd
from sklearn.model_selection import train_test_split

from src.data.cleaner import build_processed_dataframe, summarize_label_distribution
from src.data.loader import load_local_csv, load_yelp_review_full


RAW_DIR = Path("data/raw")
PROCESSED_DIR = Path("data/processed")
SPLITS_DIR = Path("data/splits")
REPORTS_DIR = Path("outputs/reports")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Download/load and preprocess review data.")
    parser.add_argument(
        "--source",
        type=str,
        default="hf",
        choices=["hf", "csv"],
        help="Data source: Hugging Face dataset or local CSV",
    )
    parser.add_argument(
        "--train_limit",
        type=int,
        default=20000,
        help="Training sample size for HF source",
    )
    parser.add_argument(
        "--test_limit",
        type=int,
        default=2000,
        help="Test sample size for HF source",
    )
    parser.add_argument(
        "--valid_ratio",
        type=float,
        default=0.2,
        help="Validation ratio split from processed train set",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed",
    )
    parser.add_argument(
        "--input_csv",
        type=str,
        default=None,
        help="Optional local CSV path when source=csv",
    )
    parser.add_argument(
        "--text_col",
        type=str,
        default="text",
        help="Text column for local CSV",
    )
    parser.add_argument(
        "--label_col",
        type=str,
        default="label",
        help="Label column for local CSV",
    )
    return parser.parse_args()


def ensure_dirs() -> None:
    for p in [RAW_DIR, PROCESSED_DIR, SPLITS_DIR, REPORTS_DIR]:
        p.mkdir(parents=True, exist_ok=True)


def save_df(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, encoding="utf-8-sig")


def main() -> None:
    args = parse_args()
    ensure_dirs()

    if args.source == "hf":
        train_raw, test_raw = load_yelp_review_full(
            train_limit=args.train_limit,
            test_limit=args.test_limit,
            seed=args.seed,
        )
    else:
        if not args.input_csv:
            raise ValueError("--input_csv is required when --source csv")

        full_raw = load_local_csv(
            csv_path=args.input_csv,
            text_col=args.text_col,
            label_col=args.label_col,
        )

        # First split into train_valid and test
        train_raw, test_raw = train_test_split(
            full_raw,
            test_size=0.2,
            random_state=args.seed,
            stratify=full_raw["original_label"],
        )
        train_raw = train_raw.reset_index(drop=True)
        test_raw = test_raw.reset_index(drop=True)
        train_raw["split"] = "train"
        test_raw["split"] = "test"

    print(f"[INFO] raw train size: {len(train_raw)}")
    print(f"[INFO] raw test size : {len(test_raw)}")

    save_df(train_raw, RAW_DIR / "train_raw.csv")
    save_df(test_raw, RAW_DIR / "test_raw.csv")

    train_processed = build_processed_dataframe(train_raw)
    test_processed = build_processed_dataframe(test_raw)

    save_df(train_processed, PROCESSED_DIR / "train_processed.csv")
    save_df(test_processed, PROCESSED_DIR / "test_processed.csv")

    train_df, valid_df = train_test_split(
        train_processed,
        test_size=args.valid_ratio,
        random_state=args.seed,
        stratify=train_processed["sentiment_label"],
    )

    train_df = train_df.reset_index(drop=True)
    valid_df = valid_df.reset_index(drop=True)
    test_df = test_processed.reset_index(drop=True)

    save_df(train_df, SPLITS_DIR / "train.csv")
    save_df(valid_df, SPLITS_DIR / "valid.csv")
    save_df(test_df, SPLITS_DIR / "test.csv")

    train_dist = summarize_label_distribution(train_df)
    valid_dist = summarize_label_distribution(valid_df)
    test_dist = summarize_label_distribution(test_df)

    save_df(train_dist, REPORTS_DIR / "train_label_distribution.csv")
    save_df(valid_dist, REPORTS_DIR / "valid_label_distribution.csv")
    save_df(test_dist, REPORTS_DIR / "test_label_distribution.csv")

    summary = {
        "source": args.source,
        "seed": args.seed,
        "train_raw_size": len(train_raw),
        "test_raw_size": len(test_raw),
        "train_size": len(train_df),
        "valid_size": len(valid_df),
        "test_size": len(test_df),
        "train_sentiment_distribution": train_df["sentiment_label"].value_counts().to_dict(),
        "valid_sentiment_distribution": valid_df["sentiment_label"].value_counts().to_dict(),
        "test_sentiment_distribution": test_df["sentiment_label"].value_counts().to_dict(),
        "negative_issue_distribution_train": (
            train_df[train_df["sentiment_label"] == "negative"]["issue_category"]
            .value_counts()
            .to_dict()
        ),
    }

    summary_path = REPORTS_DIR / "data_prep_summary.json"
    summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print("[DONE] data preparation finished")
    print("[FILES]")
    print(f" - {RAW_DIR / 'train_raw.csv'}")
    print(f" - {RAW_DIR / 'test_raw.csv'}")
    print(f" - {PROCESSED_DIR / 'train_processed.csv'}")
    print(f" - {PROCESSED_DIR / 'test_processed.csv'}")
    print(f" - {SPLITS_DIR / 'train.csv'}")
    print(f" - {SPLITS_DIR / 'valid.csv'}")
    print(f" - {SPLITS_DIR / 'test.csv'}")
    print(f" - {summary_path}")

    print("\n[SUMMARY]")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()