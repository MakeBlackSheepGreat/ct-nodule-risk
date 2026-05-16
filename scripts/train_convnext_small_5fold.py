from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.models.roi_classifier_training import train_roi_classifier
from src.reports.writers import write_csv, write_json, write_markdown
from src.utils.config import load_yaml


def _load_report(path: str | Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _metric(report: dict[str, Any], key: str) -> Any:
    validation = report.get("validation", {})
    metrics = validation.get("metrics", {}) if isinstance(validation, dict) else {}
    return metrics.get(key) if isinstance(metrics, dict) else None


def _row_from_report(fold: int, report_path: str | Path, report: dict[str, Any], status: str = "completed") -> dict[str, Any]:
    history = report.get("history", [])
    best_epoch = ""
    best_epoch_auc = None
    if isinstance(history, list) and history:
        best = max(
            history,
            key=lambda item: (
                item.get("val_metrics", {}).get("auc")
                if isinstance(item.get("val_metrics"), dict) and item.get("val_metrics", {}).get("auc") is not None
                else -1.0
            ),
        )
        best_epoch = best.get("epoch", "")
        best_epoch_auc = best.get("val_metrics", {}).get("auc") if isinstance(best.get("val_metrics"), dict) else None
    return {
        "fold": str(fold),
        "status": status,
        "auc": _metric(report, "auc"),
        "accuracy": _metric(report, "accuracy"),
        "sensitivity": _metric(report, "sensitivity"),
        "specificity": _metric(report, "specificity"),
        "precision": _metric(report, "precision"),
        "f1": _metric(report, "f1"),
        "best_epoch": best_epoch,
        "best_epoch_auc": best_epoch_auc,
        "report_path": str(report_path).replace("\\", "/"),
        "checkpoint_path": report.get("checkpoint_path", ""),
        "warnings": "|".join(report.get("warnings", [])),
    }


def _mean_std(values: list[float]) -> dict[str, float | None]:
    clean = [float(value) for value in values if value is not None and not math.isnan(float(value))]
    if not clean:
        return {"mean": None, "std": None}
    mean = sum(clean) / len(clean)
    variance = sum((value - mean) ** 2 for value in clean) / len(clean)
    return {"mean": mean, "std": math.sqrt(variance)}


def _format(value: Any) -> str:
    if value is None or value == "":
        return "n/a"
    if isinstance(value, float):
        return f"{value:.4f}"
    return str(value)


def run_5fold(config_path: str | Path) -> dict[str, Any]:
    config = load_yaml(config_path)
    experiment = config.get("experiment", {})
    train_cfg = config.get("training", {})
    output_dir = Path(experiment.get("output_dir", "artifacts/reports/convnext_small_5fold"))
    output_dir.mkdir(parents=True, exist_ok=True)
    base_config = experiment.get("base_config", "configs/train/roi_2p5d_convnext_small.yml")
    existing_reports = {str(k): v for k, v in config.get("existing_reports", {}).items()}
    rows: list[dict[str, Any]] = []
    for fold in train_cfg.get("folds", [0, 1, 2, 3, 4]):
        fold = int(fold)
        report_path = output_dir / f"convnext_small_fold{fold}.json"
        source_path = existing_reports.get(str(fold))
        if source_path and Path(source_path).exists() and bool(train_cfg.get("skip_existing", True)):
            report = _load_report(source_path)
            rows.append(_row_from_report(fold, source_path, report, status="reused_existing"))
            continue
        if report_path.exists() and bool(train_cfg.get("skip_existing", True)):
            report = _load_report(report_path)
            rows.append(_row_from_report(fold, report_path, report, status="reused_existing"))
            continue
        report = train_roi_classifier(
            base_config,
            report_path,
            overrides={
                "training": {
                    "fold": fold,
                    "epochs": int(train_cfg.get("epochs", 5)),
                    "batch_size": int(train_cfg.get("batch_size", 4)),
                    "learning_rate": float(train_cfg.get("learning_rate", 5e-5)),
                    "amp": bool(train_cfg.get("amp", True)),
                }
            },
        )
        rows.append(_row_from_report(fold, report_path, report))
        print(json.dumps(rows[-1], ensure_ascii=False), flush=True)
    metric_summary = {
        key: _mean_std([row.get(key) for row in rows])
        for key in ["auc", "accuracy", "sensitivity", "specificity", "precision", "f1", "best_epoch_auc"]
    }
    summary = {
        "config_path": str(config_path),
        "experiment": experiment,
        "fold_count": len(rows),
        "completed_or_reused_count": sum(1 for row in rows if row["status"] in {"completed", "reused_existing"}),
        "metric_summary": metric_summary,
        "folds": rows,
        "boundary": experiment.get("boundary", ""),
    }
    write_json(experiment.get("summary_json", "artifacts/reports/convnext_small_5fold_summary.json"), summary)
    write_csv(
        experiment.get("summary_csv", "artifacts/reports/convnext_small_5fold_summary.csv"),
        rows,
        [
            "fold",
            "status",
            "auc",
            "accuracy",
            "sensitivity",
            "specificity",
            "precision",
            "f1",
            "best_epoch",
            "best_epoch_auc",
            "report_path",
            "checkpoint_path",
            "warnings",
        ],
    )
    table = [
        "| Fold | Status | AUC | Accuracy | Sensitivity | Specificity | F1 | Best Epoch AUC |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in rows:
        table.append(
            "| "
            + " | ".join(
                [
                    str(row["fold"]),
                    str(row["status"]),
                    _format(row["auc"]),
                    _format(row["accuracy"]),
                    _format(row["sensitivity"]),
                    _format(row["specificity"]),
                    _format(row["f1"]),
                    _format(row["best_epoch_auc"]),
                ]
            )
            + " |"
        )
    summary_lines = [
        f"- {key}: mean={_format(value['mean'])}, std={_format(value['std'])}"
        for key, value in metric_summary.items()
    ]
    write_markdown(
        experiment.get("summary_md", "artifacts/reports/convnext_small_5fold_summary.md"),
        "ConvNeXt-Small 5-Fold Internal Validation",
        {
            "Boundary": str(experiment.get("boundary", "")),
            "Metric Summary": "\n".join(summary_lines),
            "Folds": "\n".join(table),
        },
    )
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Train/evaluate ConvNeXt-Small on all five LIDC patient-level folds.")
    parser.add_argument("--config", default="configs/experiments/convnext_small_5fold.yml")
    args = parser.parse_args()
    summary = run_5fold(args.config)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
