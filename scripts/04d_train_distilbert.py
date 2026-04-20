from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import argparse
import json
import numpy as np
import pandas as pd
from datasets import Dataset, DatasetDict
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer,
)
import evaluate


SPLITS_DIR = Path("data/splits")
REPORTS_DIR = Path("outputs/reports")
MODELS_DIR = Path("outputs/models/distilbert_sentiment")

MODEL_NAME = "distilbert-base-uncased"

LABEL2ID = {"negative": 0, "neutral": 1, "positive": 2}
ID2LABEL = {0: "negative", 1: "neutral", 2: "positive"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train lightweight DistilBERT baseline.")
    parser.add_argument("--train_limit", type=int, default=4000)
    parser.add_argument("--valid_limit", type=int, default=1000)
    parser.add_argument("--test_limit", type=int, default=1000)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--max_length", type=int, default=128)
    parser.add_argument("--train_bs", type=int, default=8)
    parser.add_argument("--eval_bs", type=int, default=16)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def load_df(name: str) -> pd.DataFrame:
    path = SPLITS_DIR / f"{name}.csv"
    if not path.exists():
        raise FileNotFoundError(path)
    return pd.read_csv(path)


def subsample_df(df: pd.DataFrame, limit: int, seed: int) -> pd.DataFrame:
    if limit is None or limit >= len(df):
        return df.reset_index(drop=True)
    return df.sample(n=limit, random_state=seed).reset_index(drop=True)


def make_dataset(df: pd.DataFrame) -> Dataset:
    out = df[["text", "sentiment_id"]].copy()
    out = out.rename(columns={"sentiment_id": "label"})
    return Dataset.from_pandas(out, preserve_index=False)


def main() -> None:
    args = parse_args()

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    train_df = subsample_df(load_df("train"), args.train_limit, args.seed)
    valid_df = subsample_df(load_df("valid"), args.valid_limit, args.seed)
    test_df = subsample_df(load_df("test"), args.test_limit, args.seed)

    print(f"[INFO] train size: {len(train_df)}")
    print(f"[INFO] valid size: {len(valid_df)}")
    print(f"[INFO] test size : {len(test_df)}")

    ds = DatasetDict({
        "train": make_dataset(train_df),
        "validation": make_dataset(valid_df),
        "test": make_dataset(test_df),
    })

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    def tokenize_fn(batch):
        return tokenizer(
            batch["text"],
            truncation=True,
            padding="max_length",
            max_length=args.max_length,
        )

    tokenized = ds.map(tokenize_fn, batched=True)

    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME,
        num_labels=3,
        id2label=ID2LABEL,
        label2id=LABEL2ID,
    )

    accuracy_metric = evaluate.load("accuracy")
    f1_metric = evaluate.load("f1")

    def compute_metrics(eval_pred):
        logits, labels = eval_pred
        preds = np.argmax(logits, axis=-1)
        acc = accuracy_metric.compute(predictions=preds, references=labels)
        macro_f1 = f1_metric.compute(predictions=preds, references=labels, average="macro")
        weighted_f1 = f1_metric.compute(predictions=preds, references=labels, average="weighted")
        return {
            "accuracy": acc["accuracy"],
            "macro_f1": macro_f1["f1"],
            "weighted_f1": weighted_f1["f1"],
        }

    training_args = TrainingArguments(
        output_dir=str(MODELS_DIR),
        eval_strategy="epoch",
        save_strategy="no",
        logging_steps=50,
        per_device_train_batch_size=args.train_bs,
        per_device_eval_batch_size=args.eval_bs,
        num_train_epochs=args.epochs,
        learning_rate=args.lr,
        weight_decay=0.01,
        report_to="none",
        seed=args.seed,
        dataloader_pin_memory=False,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized["train"],
        eval_dataset=tokenized["validation"],
        processing_class=tokenizer,
        compute_metrics=compute_metrics,
    )

    trainer.train()

    valid_metrics = trainer.evaluate(tokenized["validation"])
    test_metrics = trainer.evaluate(tokenized["test"])

    summary = {
        "model_name": MODEL_NAME,
        "train_size": len(train_df),
        "valid_size": len(valid_df),
        "test_size": len(test_df),
        "epochs": args.epochs,
        "max_length": args.max_length,
        "train_bs": args.train_bs,
        "eval_bs": args.eval_bs,
        "valid_metrics": valid_metrics,
        "test_metrics": test_metrics,
    }

    summary_path = REPORTS_DIR / "distilbert_summary.json"
    summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print("[DONE] DistilBERT finished")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()