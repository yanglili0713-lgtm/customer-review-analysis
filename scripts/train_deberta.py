from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import argparse
import json
import random

import numpy as np
import pandas as pd
import torch
import evaluate
from datasets import Dataset, DatasetDict
from sklearn.metrics import classification_report, confusion_matrix
from torch.nn import CrossEntropyLoss
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    DataCollatorWithPadding,
    TrainingArguments,
    Trainer,
    EarlyStoppingCallback,
)


SPLITS_DIR = Path("data/splits")
MODELS_DIR = Path("outputs/models")
PRED_DIR = Path("outputs/predictions")
REPORTS_DIR = Path("outputs/reports")

# 默认先用 small，云端 debug 更稳；确认通了再切 base
DEFAULT_MODEL_NAME = "microsoft/deberta-v3-small"

LABEL2ID = {
    "negative": 0,
    "neutral": 1,
    "positive": 2,
}
ID2LABEL = {
    0: "negative",
    1: "neutral",
    2: "positive",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train DeBERTa sentiment classifier.")
    parser.add_argument("--model_name", type=str, default=DEFAULT_MODEL_NAME)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--train_bs", type=int, default=8)
    parser.add_argument("--eval_bs", type=int, default=16)
    parser.add_argument("--grad_accum", type=int, default=2)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--warmup_steps", type=int, default=100)
    parser.add_argument("--max_length", type=int, default=256)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train_limit", type=int, default=None)
    parser.add_argument("--valid_limit", type=int, default=None)
    parser.add_argument("--test_limit", type=int, default=None)
    parser.add_argument("--no_class_weight", action="store_true")
    parser.add_argument("--early_stopping_patience", type=int, default=2)
    parser.add_argument("--disable_fp16", action="store_true")
    return parser.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_split(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Split file not found: {path}")
    return pd.read_csv(path)


def maybe_limit_df(df: pd.DataFrame, limit: int | None, seed: int) -> pd.DataFrame:
    if limit is None or limit >= len(df):
        return df.reset_index(drop=True)
    return df.sample(n=limit, random_state=seed).reset_index(drop=True)


def make_dataset(df: pd.DataFrame) -> Dataset:
    required_cols = {"text", "sentiment_id"}
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    out = df[["text", "sentiment_id"]].copy()
    out = out.rename(columns={"sentiment_id": "label"})
    return Dataset.from_pandas(out, preserve_index=False)


def compute_class_weights(labels: list[int]) -> torch.Tensor:
    counts = np.bincount(labels, minlength=3)
    total = counts.sum()
    num_classes = len(counts)
    weights = total / (num_classes * np.maximum(counts, 1))
    weights = weights / weights.mean()
    return torch.tensor(weights, dtype=torch.float32)


class WeightedTrainer(Trainer):
    def __init__(self, *args, class_weights: torch.Tensor | None = None, **kwargs):
        super().__init__(*args, **kwargs)
        self.class_weights = class_weights

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        labels = inputs.get("labels")
        model_inputs = {k: v for k, v in inputs.items() if k != "labels"}

        outputs = model(**model_inputs)
        logits = outputs.get("logits")

        if self.class_weights is not None:
            weight = self.class_weights.to(device=logits.device, dtype=logits.dtype)
            loss_fct = CrossEntropyLoss(weight=weight)
        else:
            loss_fct = CrossEntropyLoss()

        loss = loss_fct(logits.view(-1, model.config.num_labels), labels.view(-1))
        return (loss, outputs) if return_outputs else loss


def build_predictions_df(
    original_df: pd.DataFrame,
    probs: np.ndarray,
    preds: np.ndarray,
) -> pd.DataFrame:
    out = original_df.copy().reset_index(drop=True)
    out["pred_sentiment_id"] = preds
    out["pred_sentiment_label"] = out["pred_sentiment_id"].map(ID2LABEL)
    out["prob_negative"] = probs[:, 0]
    out["prob_neutral"] = probs[:, 1]
    out["prob_positive"] = probs[:, 2]
    out["pred_confidence"] = probs.max(axis=1)
    return out


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    PRED_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    output_dir = MODELS_DIR / "deberta_sentiment"

    train_df = maybe_limit_df(load_split(SPLITS_DIR / "train.csv"), args.train_limit, args.seed)
    valid_df = maybe_limit_df(load_split(SPLITS_DIR / "valid.csv"), args.valid_limit, args.seed)
    test_df = maybe_limit_df(load_split(SPLITS_DIR / "test.csv"), args.test_limit, args.seed)

    print(f"[INFO] train size: {len(train_df)}")
    print(f"[INFO] valid size: {len(valid_df)}")
    print(f"[INFO] test size : {len(test_df)}")

    dataset = DatasetDict(
        {
            "train": make_dataset(train_df),
            "validation": make_dataset(valid_df),
            "test": make_dataset(test_df),
        }
    )

    tokenizer = AutoTokenizer.from_pretrained(args.model_name)

    def tokenize_fn(batch):
        return tokenizer(
            batch["text"],
            truncation=True,
            max_length=args.max_length,
        )

    tokenized = dataset.map(tokenize_fn, batched=True)
    data_collator = DataCollatorWithPadding(tokenizer=tokenizer)

    model = AutoModelForSequenceClassification.from_pretrained(
        args.model_name,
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

    class_weights = None if args.no_class_weight else compute_class_weights(
        train_df["sentiment_id"].astype(int).tolist()
    )
    if class_weights is not None:
        print(f"[INFO] class_weights: {class_weights.tolist()}")

    use_fp16 = torch.cuda.is_available() and (not args.disable_fp16)

    training_args = TrainingArguments(
        output_dir=str(output_dir),
        eval_strategy="epoch",
        save_strategy="epoch",
        logging_steps=20,
        per_device_train_batch_size=args.train_bs,
        per_device_eval_batch_size=args.eval_bs,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        num_train_epochs=args.epochs,
        weight_decay=args.weight_decay,
        warmup_steps=args.warmup_steps,
        load_best_model_at_end=True,
        metric_for_best_model="eval_macro_f1",
        greater_is_better=True,
        save_total_limit=2,
        report_to="none",
        seed=args.seed,
        dataloader_num_workers=0,
        dataloader_pin_memory=torch.cuda.is_available(),
        fp16=use_fp16,
    )

    trainer = WeightedTrainer(
        model=model,
        args=training_args,
        train_dataset=tokenized["train"],
        eval_dataset=tokenized["validation"],
        processing_class=tokenizer,
        data_collator=data_collator,
        compute_metrics=compute_metrics,
        class_weights=class_weights,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=args.early_stopping_patience)],
    )

    trainer.train()

    trainer.save_model(str(output_dir))
    tokenizer.save_pretrained(str(output_dir))

    valid_metrics = trainer.evaluate(tokenized["validation"])
    test_metrics = trainer.evaluate(tokenized["test"])

    valid_pred = trainer.predict(tokenized["validation"])
    test_pred = trainer.predict(tokenized["test"])

    valid_logits = valid_pred.predictions
    test_logits = test_pred.predictions

    valid_probs = torch.softmax(torch.tensor(valid_logits), dim=-1).numpy()
    test_probs = torch.softmax(torch.tensor(test_logits), dim=-1).numpy()

    valid_preds = np.argmax(valid_logits, axis=-1)
    test_preds = np.argmax(test_logits, axis=-1)

    valid_report = classification_report(
        valid_df["sentiment_id"].astype(int).tolist(),
        valid_preds,
        labels=[0, 1, 2],
        target_names=["negative", "neutral", "positive"],
        zero_division=0,
    )
    test_report = classification_report(
        test_df["sentiment_id"].astype(int).tolist(),
        test_preds,
        labels=[0, 1, 2],
        target_names=["negative", "neutral", "positive"],
        zero_division=0,
    )

    valid_cm = confusion_matrix(
        valid_df["sentiment_id"].astype(int).tolist(),
        valid_preds,
        labels=[0, 1, 2],
    ).tolist()
    test_cm = confusion_matrix(
        test_df["sentiment_id"].astype(int).tolist(),
        test_preds,
        labels=[0, 1, 2],
    ).tolist()

    valid_out = build_predictions_df(valid_df, valid_probs, valid_preds)
    test_out = build_predictions_df(test_df, test_probs, test_preds)

    valid_out.to_csv(PRED_DIR / "valid_predictions_deberta.csv", index=False, encoding="utf-8-sig")
    test_out.to_csv(PRED_DIR / "test_predictions_deberta.csv", index=False, encoding="utf-8-sig")

    (REPORTS_DIR / "deberta_valid_report.txt").write_text(valid_report, encoding="utf-8")
    (REPORTS_DIR / "deberta_test_report.txt").write_text(test_report, encoding="utf-8")

    summary = {
        "model_name": args.model_name,
        "params": {
            "epochs": args.epochs,
            "train_bs": args.train_bs,
            "eval_bs": args.eval_bs,
            "grad_accum": args.grad_accum,
            "lr": args.lr,
            "weight_decay": args.weight_decay,
            "warmup_steps": args.warmup_steps,
            "max_length": args.max_length,
            "seed": args.seed,
            "use_class_weight": not args.no_class_weight,
            "class_weights": class_weights.tolist() if class_weights is not None else None,
            "fp16": use_fp16,
        },
        "train_size": len(train_df),
        "valid_size": len(valid_df),
        "test_size": len(test_df),
        "valid_metrics": valid_metrics,
        "test_metrics": test_metrics,
        "valid_confusion_matrix": valid_cm,
        "test_confusion_matrix": test_cm,
    }

    summary_path = REPORTS_DIR / "deberta_summary.json"
    summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print("\n[VALID REPORT]")
    print(valid_report)
    print("\n[TEST REPORT]")
    print(test_report)
    print("\n[DONE] DeBERTa training finished")
    print("[FILES]")
    print(f" - {output_dir}")
    print(f" - {PRED_DIR / 'valid_predictions_deberta.csv'}")
    print(f" - {PRED_DIR / 'test_predictions_deberta.csv'}")
    print(f" - {REPORTS_DIR / 'deberta_valid_report.txt'}")
    print(f" - {REPORTS_DIR / 'deberta_test_report.txt'}")
    print(f" - {summary_path}")
    print("\n[SUMMARY]")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()