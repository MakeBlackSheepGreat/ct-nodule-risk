from __future__ import annotations

import math
from typing import Any

import numpy as np
from sklearn.metrics import log_loss

EPS = 1e-6


def clip_probabilities(scores: list[float] | np.ndarray) -> np.ndarray:
    return np.clip(np.asarray(scores, dtype=np.float64), EPS, 1.0 - EPS)


def logit(scores: list[float] | np.ndarray) -> np.ndarray:
    clipped = clip_probabilities(scores)
    return np.log(clipped / (1.0 - clipped))


def sigmoid(values: list[float] | np.ndarray) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64)
    return 1.0 / (1.0 + np.exp(-arr))


def brier_score(y_true: list[int], y_score: list[float]) -> float:
    truth = np.asarray(y_true, dtype=np.float64)
    score = clip_probabilities(y_score)
    return float(np.mean((score - truth) ** 2))


def nll_score(y_true: list[int], y_score: list[float]) -> float | None:
    if len(set(y_true)) < 2:
        return None
    return float(log_loss(y_true, clip_probabilities(y_score), labels=[0, 1]))


def fit_platt(y_true: list[int], y_score: list[float]) -> dict[str, Any]:
    if len(set(y_true)) < 2:
        return {"method": "identity", "a": 1.0, "b": 0.0, "status": "blocked_single_class"}
    x = logit(y_score)
    y = np.asarray(y_true, dtype=np.float64)
    a = 1.0
    b = 0.0
    lr = 0.05
    for _ in range(2000):
        pred = sigmoid(a * x + b)
        error = pred - y
        grad_a = float(np.mean(error * x))
        grad_b = float(np.mean(error))
        a -= lr * grad_a
        b -= lr * grad_b
        if abs(grad_a) + abs(grad_b) < 1e-8:
            break
    return {
        "method": "platt",
        "a": float(a),
        "b": float(b),
        "status": "fitted_lidc_oof_only",
    }


def apply_calibration(y_score: list[float] | np.ndarray, calibration: dict[str, Any] | None) -> list[float]:
    if not calibration or calibration.get("method", "identity") in {"", "none", "identity"}:
        return [float(item) for item in y_score]
    if calibration.get("method") != "platt":
        raise ValueError(f"Unsupported calibration method: {calibration.get('method')}")
    a = float(calibration.get("a", 1.0))
    b = float(calibration.get("b", 0.0))
    calibrated = sigmoid(a * logit(y_score) + b)
    return [float(min(1.0, max(0.0, item))) for item in calibrated]


def calibration_metrics(y_true: list[int], y_score: list[float]) -> dict[str, float | None]:
    return {
        "brier": brier_score(y_true, y_score),
        "nll": nll_score(y_true, y_score),
    }


def finite_or_none(value: float | None) -> float | None:
    return value if value is not None and math.isfinite(value) else None
