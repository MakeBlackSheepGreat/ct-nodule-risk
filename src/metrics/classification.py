from __future__ import annotations

import math
from collections.abc import Iterable
from typing import Any

from sklearn.metrics import (
    average_precision_score,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)


def confusion_counts(y_true: Iterable[int], y_pred: Iterable[int]) -> dict[str, int]:
    counts = {"tp": 0, "tn": 0, "fp": 0, "fn": 0}
    for truth, pred in zip(y_true, y_pred, strict=False):
        if truth == 1 and pred == 1:
            counts["tp"] += 1
        elif truth == 0 and pred == 0:
            counts["tn"] += 1
        elif truth == 0 and pred == 1:
            counts["fp"] += 1
        elif truth == 1 and pred == 0:
            counts["fn"] += 1
    return counts


def safe_div(num: float, den: float) -> float | None:
    return float(num / den) if den else None


def _sklearn_metric(func, y_true: list[int], y_score: list[float]) -> float | None:
    if len(set(y_true)) < 2:
        return None
    try:
        return float(func(y_true, y_score))
    except ValueError:
        return None


def binary_metrics(y_true: list[int], y_score: list[float], threshold: float = 0.5) -> dict[str, Any]:
    y_pred = [1 if s >= threshold else 0 for s in y_score]
    c = confusion_counts(y_true, y_pred)
    tp, tn, fp, fn = c["tp"], c["tn"], c["fp"], c["fn"]
    precision = safe_div(tp, tp + fp)
    recall = safe_div(tp, tp + fn)
    specificity = safe_div(tn, tn + fp)
    accuracy = safe_div(tp + tn, tp + tn + fp + fn)
    f1 = safe_div(2 * precision * recall, precision + recall) if precision is not None and recall is not None and (precision + recall) else None
    return {
        "accuracy": accuracy,
        "sensitivity": recall,
        "recall": recall,
        "specificity": specificity,
        "precision": precision,
        "f1": f1,
        "auc": _sklearn_metric(roc_auc_score, y_true, y_score),
        "average_precision": _sklearn_metric(average_precision_score, y_true, y_score),
        "confusion_matrix": [[tn, fp], [fn, tp]],
        "selected_threshold": threshold,
    }


def roc_curve_points(y_true: list[int], y_score: list[float]) -> list[dict[str, float | None]]:
    if len(set(y_true)) < 2:
        return []
    fpr, tpr, thresholds = roc_curve(y_true, y_score)
    return [
        {"fpr": float(fp), "tpr": float(tp), "threshold": None if math.isinf(float(th)) else float(th)}
        for fp, tp, th in zip(fpr, tpr, thresholds, strict=False)
    ]


def pr_curve_points(y_true: list[int], y_score: list[float]) -> list[dict[str, float]]:
    if len(set(y_true)) < 2:
        return []
    precision, recall, thresholds = precision_recall_curve(y_true, y_score)
    rows: list[dict[str, float]] = []
    for index, (p_value, r_value) in enumerate(zip(precision, recall, strict=False)):
        threshold = float(thresholds[index]) if index < len(thresholds) else 1.0
        rows.append({"precision": float(p_value), "recall": float(r_value), "threshold": threshold})
    return rows


def three_class_macro_f1(y_true: list[str], y_pred: list[str]) -> dict[str, float | None]:
    labels = sorted(set(y_true) | set(y_pred))
    f1s = []
    for label in labels:
        tp = sum(t == label and p == label for t, p in zip(y_true, y_pred, strict=False))
        fp = sum(t != label and p == label for t, p in zip(y_true, y_pred, strict=False))
        fn = sum(t == label and p != label for t, p in zip(y_true, y_pred, strict=False))
        precision = safe_div(tp, tp + fp)
        recall = safe_div(tp, tp + fn)
        f1s.append(safe_div(2 * precision * recall, precision + recall) if precision is not None and recall is not None and (precision + recall) else 0.0)
    return {"macro_f1": sum(f1s) / len(f1s) if f1s else None}
