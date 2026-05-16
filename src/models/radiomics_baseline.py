from __future__ import annotations

import csv
import pickle
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from src.metrics.classification import binary_metrics
from src.reports.experiment_log import build_experiment_log, write_experiment_log
from src.reports.writers import write_json
from src.utils.config import load_yaml
from src.utils.paths import ensure_dir, safe_relative_path


def _read_feature_rows(path: str | Path) -> tuple[list[dict[str, str]], list[str]]:
    with Path(path).open("r", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    feature_columns = [column for column in rows[0].keys() if column.startswith("feature_")] if rows else []
    return rows, feature_columns


def _fold_split(rows: list[dict[str, str]], fold: int | str) -> tuple[list[dict[str, str]], list[dict[str, str]], dict[str, Any]] | None:
    fold_text = str(fold)
    available_folds = sorted({row.get("fold", "") for row in rows if row.get("fold", "") != ""})
    if len(available_folds) < 2 or fold_text not in available_folds:
        return None
    train_rows = [row for row in rows if row.get("fold") != fold_text]
    val_rows = [row for row in rows if row.get("fold") == fold_text]
    if len({row["label"] for row in train_rows}) < 2 or len({row["label"] for row in val_rows}) < 2:
        return None
    train_patients = {row["patient_id"] for row in train_rows}
    val_patients = {row["patient_id"] for row in val_rows}
    leakage_patients = sorted(train_patients & val_patients)
    if leakage_patients:
        raise ValueError(f"Patient leakage detected for fold {fold_text}: {leakage_patients[:5]}")
    return train_rows, val_rows, {
        "strategy": "patient_level_kfold_from_metadata",
        "fold": fold_text,
        "available_folds": available_folds,
        "train_patients": len(train_patients),
        "val_patients": len(val_patients),
        "train_rows": len(train_rows),
        "val_rows": len(val_rows),
        "leakage_detected": False,
    }


def _matrix(rows: list[dict[str, str]], feature_columns: list[str]) -> tuple[list[list[float]], list[int]]:
    return [[float(row[column]) for column in feature_columns] for row in rows], [int(row["label"]) for row in rows]


def _sigmoid(values: np.ndarray) -> np.ndarray:
    clipped = np.clip(values, -50.0, 50.0)
    return 1.0 / (1.0 + np.exp(-clipped))


def _fit_numpy_logistic(
    rows: list[dict[str, str]],
    feature_columns: list[str],
    max_iter: int,
    learning_rate: float,
    class_weight: str | None,
    l2: float = 1e-3,
) -> dict[str, Any]:
    x_raw, y_raw = _matrix(rows, feature_columns)
    x = np.asarray(x_raw, dtype=np.float64)
    y = np.asarray(y_raw, dtype=np.float64)
    mean = x.mean(axis=0)
    std = x.std(axis=0)
    std[std == 0.0] = 1.0
    x_scaled = (x - mean) / std
    x_design = np.concatenate([np.ones((x_scaled.shape[0], 1), dtype=np.float64), x_scaled], axis=1)
    weights = np.zeros(x_design.shape[1], dtype=np.float64)
    sample_weight = np.ones_like(y, dtype=np.float64)
    if class_weight == "balanced":
        counts = np.bincount(y.astype(int), minlength=2)
        class_weights = counts.sum() / (2.0 * np.maximum(counts, 1))
        sample_weight = class_weights[y.astype(int)]
    denom = float(sample_weight.sum()) or 1.0
    for _ in range(max_iter):
        probabilities = _sigmoid(x_design @ weights)
        gradient = (x_design.T @ ((probabilities - y) * sample_weight)) / denom
        gradient[1:] += l2 * weights[1:]
        weights -= learning_rate * gradient
    return {
        "kind": "numpy_logistic_regression",
        "weights": weights.tolist(),
        "mean": mean.tolist(),
        "std": std.tolist(),
        "feature_columns": feature_columns,
    }


def _predict_numpy_logistic(model: dict[str, Any], rows: list[dict[str, str]], feature_columns: list[str]) -> list[float]:
    x_raw, _ = _matrix(rows, feature_columns)
    x = np.asarray(x_raw, dtype=np.float64)
    mean = np.asarray(model["mean"], dtype=np.float64)
    std = np.asarray(model["std"], dtype=np.float64)
    weights = np.asarray(model["weights"], dtype=np.float64)
    x_scaled = (x - mean) / std
    x_design = np.concatenate([np.ones((x_scaled.shape[0], 1), dtype=np.float64), x_scaled], axis=1)
    return [float(item) for item in _sigmoid(x_design @ weights).tolist()]


def _evaluate(model: Any, rows: list[dict[str, str]], feature_columns: list[str]) -> dict[str, Any]:
    _, y = _matrix(rows, feature_columns)
    scores = _predict_numpy_logistic(model, rows, feature_columns)
    return {"metrics": binary_metrics(y, scores, threshold=0.5), "sample_count": len(y)}


def train_radiomics_baseline(
    config_path: str | Path,
    output_json: str | Path,
    dry_run: bool = False,
    overrides: dict[str, Any] | None = None,
) -> dict[str, Any]:
    config = load_yaml(config_path)
    if overrides:
        training_overrides = overrides.get("training", {})
        if training_overrides:
            config.setdefault("training", {}).update(training_overrides)
    data = config.get("data", {})
    training = config.get("training", {})
    model_cfg = config.get("model", {})
    features_csv = Path(data.get("features_csv", "data/processed/radiomics/lidc_radiomics.csv"))
    run_id = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    if not features_csv.exists():
        report = {
            "run_id": run_id,
            "dry_run": dry_run,
            "status": "blocked",
            "blocking_reasons": ["features_csv_missing"],
            "features_csv": safe_relative_path(features_csv),
        }
        write_json(output_json, report)
        return report
    rows, feature_columns = _read_feature_rows(features_csv)
    clean_rows = [row for row in rows if row.get("label") in {"0", "1"}]
    if len(clean_rows) < 2 or len({row["label"] for row in clean_rows}) < 2:
        report = {
            "run_id": run_id,
            "dry_run": dry_run,
            "status": "blocked",
            "blocking_reasons": ["need_at_least_two_classes"],
            "row_count": len(clean_rows),
        }
        write_json(output_json, report)
        return report
    fold = training.get("fold", 1)
    fold_split = _fold_split(clean_rows, fold)
    if fold_split is None:
        train_rows = clean_rows
        val_rows = clean_rows
        split_summary = {
            "strategy": "same_data_smoke_eval",
            "fold": str(fold),
            "train_rows": len(train_rows),
            "val_rows": len(val_rows),
            "leakage_detected": None,
        }
    else:
        train_rows, val_rows, split_summary = fold_split
    model = _fit_numpy_logistic(
        train_rows,
        feature_columns,
        max_iter=int(training.get("max_iter", 1000)),
        learning_rate=float(training.get("learning_rate", 0.05)),
        class_weight=training.get("class_weight", "balanced"),
    )
    train_report = _evaluate(model, train_rows, feature_columns)
    val_report = _evaluate(model, val_rows, feature_columns)
    metrics = val_report["metrics"]
    formal_training = split_summary["strategy"] == "patient_level_kfold_from_metadata" and len(clean_rows) >= 100
    run_suffix = f"fold{split_summary.get('fold', fold)}" if formal_training else "smoke"
    checkpoint_path = Path("artifacts/checkpoints") / f"{model_cfg.get('version_prefix', 'radiomics-logreg')}_{run_id}_{run_suffix}.pkl"
    if not dry_run:
        ensure_dir(checkpoint_path.parent)
        with checkpoint_path.open("wb") as f:
            pickle.dump({"model": model, "feature_columns": feature_columns, "config": config}, f)
    report = {
        "run_id": run_id,
        "dry_run": dry_run,
        "status": "dry_run" if dry_run else "completed",
        "formal_training": formal_training,
        "features_csv": safe_relative_path(features_csv),
        "row_count": len(clean_rows),
        "feature_columns": feature_columns,
        "split_summary": split_summary,
        "train": train_report,
        "validation": val_report,
        "metrics": metrics,
        "checkpoint_path": "" if dry_run else safe_relative_path(checkpoint_path),
        "warnings": [] if formal_training else ["smoke_training_only_not_formal_performance"],
    }
    write_json(output_json, report)
    log = build_experiment_log(
        run_id=run_id,
        command="train_radiomics",
        config_path=config_path,
        metrics=metrics,
        warnings=["dry_run_no_checkpoint"] if dry_run else [],
        artifacts=[output_json],
        checkpoint_path=None if dry_run else checkpoint_path,
    )
    write_experiment_log(Path(output_json).with_name(Path(output_json).stem + "_experiment_log.json"), log)
    return report
