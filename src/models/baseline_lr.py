from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)


ID2LABEL = {
    0: "negative",
    1: "neutral",
    2: "positive",
}


@dataclass
class BaselineResult:
    split_name: str
    accuracy: float
    macro_f1: float
    weighted_f1: float
    per_class_metrics: dict[str, dict[str, float]]
    confusion_matrix: list[list[int]]
    classification_report_text: str
    y_true: list[int]
    y_pred: list[int]


def build_logistic_regression(
    max_iter: int = 1000,
    C: float = 1.0,
    random_state: int = 42,
) -> LogisticRegression:
    return LogisticRegression(
        max_iter=max_iter,
        C=C,
        random_state=random_state,
        solver="lbfgs",
        multi_class="auto",
        n_jobs=None,
    )


def train_logistic_regression(
    X_train,
    y_train,
    max_iter: int = 1000,
    C: float = 1.0,
    random_state: int = 42,
) -> LogisticRegression:
    model = build_logistic_regression(
        max_iter=max_iter,
        C=C,
        random_state=random_state,
    )
    model.fit(X_train, y_train)
    return model


def evaluate_classifier(
    model: LogisticRegression,
    X,
    y_true,
    split_name: str,
) -> BaselineResult:
    y_pred = model.predict(X)

    accuracy = accuracy_score(y_true, y_pred)
    macro_f1 = f1_score(y_true, y_pred, average="macro")
    weighted_f1 = f1_score(y_true, y_pred, average="weighted")

    labels = [0, 1, 2]
    target_names = [ID2LABEL[x] for x in labels]

    report_dict = classification_report(
        y_true,
        y_pred,
        labels=labels,
        target_names=target_names,
        output_dict=True,
        zero_division=0,
    )
    report_text = classification_report(
        y_true,
        y_pred,
        labels=labels,
        target_names=target_names,
        zero_division=0,
    )

    cm = confusion_matrix(y_true, y_pred, labels=labels)

    per_class_metrics: dict[str, dict[str, float]] = {}
    for name in target_names:
        cls_info = report_dict.get(name, {})
        per_class_metrics[name] = {
            "precision": float(cls_info.get("precision", 0.0)),
            "recall": float(cls_info.get("recall", 0.0)),
            "f1-score": float(cls_info.get("f1-score", 0.0)),
            "support": float(cls_info.get("support", 0.0)),
        }

    return BaselineResult(
        split_name=split_name,
        accuracy=float(accuracy),
        macro_f1=float(macro_f1),
        weighted_f1=float(weighted_f1),
        per_class_metrics=per_class_metrics,
        confusion_matrix=cm.tolist(),
        classification_report_text=report_text,
        y_true=list(map(int, y_true)),
        y_pred=list(map(int, y_pred)),
    )