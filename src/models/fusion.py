from __future__ import annotations

from typing import Any

import numpy as np

from src.metrics.calibration import clip_probabilities, logit, sigmoid


def normalized_weights(count: int, weights: list[float] | None = None) -> np.ndarray:
    if count <= 0:
        raise ValueError("count must be positive")
    if weights is None:
        arr = np.ones(count, dtype=np.float64)
    else:
        arr = np.asarray(weights, dtype=np.float64)
        if arr.shape[0] != count:
            raise ValueError("weights length must match score count")
        if np.any(arr < 0.0):
            raise ValueError("weights must be non-negative")
        if float(arr.sum()) <= 0.0:
            raise ValueError("weights must sum to a positive value")
    return arr / arr.sum()


def probability_average(scores: list[float] | np.ndarray, weights: list[float] | None = None) -> float:
    arr = clip_probabilities(scores)
    return float(np.average(arr, weights=normalized_weights(arr.shape[0], weights)))


def logit_average(scores: list[float] | np.ndarray, weights: list[float] | None = None) -> float:
    arr = clip_probabilities(scores)
    fused_logit = np.average(logit(arr), weights=normalized_weights(arr.shape[0], weights))
    return float(sigmoid(fused_logit))


def logit_stack(scores: list[float] | np.ndarray, coefficients: list[float], intercept: float = 0.0) -> float:
    arr = clip_probabilities(scores)
    coef = np.asarray(coefficients, dtype=np.float64)
    if coef.shape[0] != arr.shape[0]:
        raise ValueError("coefficients length must match score count")
    return float(sigmoid(float(np.dot(logit(arr), coef) + float(intercept))))


def fuse_member_scores(scores: list[float] | np.ndarray, fusion: dict[str, Any] | None, weights: list[float] | None = None) -> float:
    cfg = fusion or {}
    method = str(cfg.get("method", "probability_average") or "probability_average")
    if method in {"probability_average", "mean", "weighted_probability_average"}:
        return probability_average(scores, cfg.get("member_weights") or weights)
    if method in {"logit_average", "weighted_logit_average"}:
        return logit_average(scores, cfg.get("member_weights") or weights)
    if method == "logit_stack":
        return logit_stack(scores, cfg.get("coefficients", []), float(cfg.get("intercept", 0.0)))
    raise ValueError(f"Unsupported fusion method: {method}")


def fit_logit_stack(
    y_true: list[int],
    member_scores: np.ndarray,
    *,
    l2_c: float = 1.0,
    random_state: int = 42,
) -> dict[str, Any]:
    from sklearn.linear_model import LogisticRegression

    scores = np.asarray(member_scores, dtype=np.float64)
    if scores.ndim != 2:
        raise ValueError("member_scores must be N,M")
    if scores.shape[0] != len(y_true):
        raise ValueError("member_scores row count must match y_true")
    if len(set(int(item) for item in y_true)) < 2:
        return {"method": "probability_average", "status": "blocked_single_class"}
    model = LogisticRegression(
        C=float(l2_c),
        solver="liblinear",
        max_iter=2000,
        random_state=int(random_state),
    )
    model.fit(logit(scores), np.asarray(y_true, dtype=np.int64))
    return {
        "method": "logit_stack",
        "coefficients": [float(item) for item in model.coef_[0].tolist()],
        "intercept": float(model.intercept_[0]),
        "l2_c": float(l2_c),
        "status": "fitted_lidc_oof_only",
    }
