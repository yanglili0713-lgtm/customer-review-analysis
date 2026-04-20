from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification


ID2LABEL = {
    0: "negative",
    1: "neutral",
    2: "positive",
}


class DebertaSentimentClassifier:
    def __init__(
        self,
        model_dir: str | Path = "outputs/models/deberta_sentiment",
        device: str | None = None,
        max_length: int = 256,
    ) -> None:
        self.model_dir = Path(model_dir)
        if not self.model_dir.exists():
            raise FileNotFoundError(f"Model directory not found: {self.model_dir}")

        if device is None:
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device

        self.max_length = max_length

        # 先尝试 fast tokenizer；如果失败，则回退到 slow tokenizer
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(
                self.model_dir,
                use_fast=True,
            )
        except Exception:
            self.tokenizer = AutoTokenizer.from_pretrained(
                self.model_dir,
                use_fast=False,
            )

        self.model = AutoModelForSequenceClassification.from_pretrained(self.model_dir)
        self.model.to(self.device)
        self.model.eval()

    def predict_proba(
        self,
        texts: Sequence[str],
        batch_size: int = 16,
    ) -> np.ndarray:
        all_probs = []

        with torch.no_grad():
            for start in range(0, len(texts), batch_size):
                batch = list(texts[start:start + batch_size])

                encoded = self.tokenizer(
                    batch,
                    truncation=True,
                    padding=True,
                    max_length=self.max_length,
                    return_tensors="pt",
                )
                encoded = {k: v.to(self.device) for k, v in encoded.items()}

                outputs = self.model(**encoded)
                probs = torch.softmax(outputs.logits, dim=-1).cpu().numpy()
                all_probs.append(probs)

        if not all_probs:
            return np.zeros((0, 3), dtype=np.float32)

        return np.vstack(all_probs)

    def predict(
        self,
        texts: Sequence[str],
        batch_size: int = 16,
    ) -> list[dict]:
        probs = self.predict_proba(texts, batch_size=batch_size)
        preds = probs.argmax(axis=1)

        results = []
        for text, pred_id, prob in zip(texts, preds, probs):
            results.append(
                {
                    "text": text,
                    "pred_id": int(pred_id),
                    "pred_label": ID2LABEL[int(pred_id)],
                    "prob_negative": float(prob[0]),
                    "prob_neutral": float(prob[1]),
                    "prob_positive": float(prob[2]),
                    "pred_confidence": float(prob.max()),
                }
            )
        return results

    def predict_one(self, text: str) -> dict:
        return self.predict([text], batch_size=1)[0]