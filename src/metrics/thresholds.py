from __future__ import annotations

from src.metrics.classification import binary_metrics


def threshold_sweep(y_true: list[int], y_score: list[float], thresholds: list[float] | None = None) -> list[dict[str, float]]:
    thresholds = thresholds or [i / 100 for i in range(5, 100, 5)]
    rows = []
    for threshold in thresholds:
        metrics = binary_metrics(y_true, y_score, threshold)
        rows.append({"threshold": threshold, **{k: v for k, v in metrics.items() if isinstance(v, float)}})
    return rows


def choose_threshold_by_f1(y_true: list[int], y_score: list[float]) -> float:
    rows = threshold_sweep(y_true, y_score)
    return max(rows, key=lambda r: (r.get("f1") if r.get("f1") is not None else -1.0))["threshold"]


def threshold_analysis(y_true: list[int], y_score: list[float], selected_threshold: float) -> dict[str, object]:
    sweep = threshold_sweep(y_true, y_score)
    best_f1_row = max(sweep, key=lambda r: (r.get("f1") if r.get("f1") is not None else -1.0), default={})
    selected = binary_metrics(y_true, y_score, selected_threshold)
    return {
        "source": "runtime_config_fixed_threshold",
        "selected_threshold": selected_threshold,
        "selected_metrics": {k: v for k, v in selected.items() if k != "confusion_matrix"},
        "best_f1_threshold": best_f1_row.get("threshold"),
        "best_f1": best_f1_row.get("f1"),
        "sweep": sweep,
    }
