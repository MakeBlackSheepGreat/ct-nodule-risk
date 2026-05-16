from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.reports.writers import write_csv, write_json, write_markdown
from src.utils.config import load_yaml


def _slug(value: str) -> str:
    return (
        value.lower()
        .replace("/", "_")
        .replace("\\", "_")
        .replace(".", "_")
        .replace("-", "_")
        .replace(" ", "_")
    )


def _merge_model_config(config: dict[str, Any], model_entry: dict[str, Any]) -> dict[str, Any]:
    model_defaults = dict(config.get("model_defaults", {}))
    training_defaults = dict(config.get("training_defaults", {}))
    model_training = dict(model_entry.get("training", {}))
    model = {
        **model_defaults,
        "family": model_entry["family"],
        "timm_name": model_entry["timm_name"],
        "version_prefix": model_entry["version_prefix"],
        "pretrained": bool(model_entry.get("pretrained", model_defaults.get("pretrained", True))),
    }
    return {
        "model": model,
        "data": dict(config.get("data", {})),
        "training": {**training_defaults, **model_training},
    }


def _report_stem(model_entry: dict[str, Any]) -> str:
    return f"{_slug(str(model_entry['id']))}_fold0"


def _write_generated_config(
    generated_config_dir: Path,
    model_entry: dict[str, Any],
    run_config: dict[str, Any],
) -> Path:
    generated_config_dir.mkdir(parents=True, exist_ok=True)
    path = generated_config_dir / f"{_report_stem(model_entry)}.yml"
    path.write_text(yaml.safe_dump(run_config, sort_keys=False, allow_unicode=False), encoding="utf-8")
    return path


def _extract_metrics(report_path: Path) -> dict[str, Any]:
    if not report_path.exists():
        return {}
    try:
        report = json.loads(report_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return {}
    validation = report.get("validation", {})
    metrics = validation.get("metrics", {})
    metric_warnings = _metric_warnings(metrics)
    return {
        "auc": metrics.get("auc"),
        "accuracy": metrics.get("accuracy"),
        "sensitivity": metrics.get("sensitivity"),
        "specificity": metrics.get("specificity"),
        "precision": metrics.get("precision"),
        "f1": metrics.get("f1"),
        "checkpoint_path": report.get("checkpoint_path"),
        "warnings": report.get("warnings", []),
        "metric_warnings": metric_warnings,
        "device": report.get("device"),
        "epochs": report.get("epochs"),
        "batch_size": report.get("batch_size"),
    }


def _metric_warnings(metrics: dict[str, Any]) -> list[str]:
    warnings: list[str] = []
    sensitivity = metrics.get("sensitivity")
    specificity = metrics.get("specificity")
    auc = metrics.get("auc")
    if sensitivity == 0.0 and specificity == 1.0:
        warnings.append("fixed_0p5_threshold_all_low_risk_predictions")
    if sensitivity == 1.0 and specificity == 0.0:
        warnings.append("fixed_0p5_threshold_all_high_risk_predictions")
    if auc is not None and float(auc) < 0.5:
        warnings.append("auc_below_random_on_fold0_validation")
    return warnings


def _command_for(config_path: Path, report_path: Path) -> list[str]:
    return [
        sys.executable,
        "scripts/train_roi_classifier.py",
        "--config",
        str(config_path),
        "--output",
        str(report_path),
        "--fold",
        "0",
    ]


def _run_one(
    model_entry: dict[str, Any],
    run_config: dict[str, Any],
    output_dir: Path,
    generated_config_dir: Path,
    skip_existing: bool,
    dry_run: bool,
) -> dict[str, Any]:
    report_path = output_dir / f"{_report_stem(model_entry)}.json"
    config_path = _write_generated_config(generated_config_dir, model_entry, run_config)
    row: dict[str, Any] = {
        "id": model_entry["id"],
        "display_name": model_entry.get("display_name", model_entry["id"]),
        "family": model_entry["family"],
        "timm_name": model_entry["timm_name"],
        "config_path": str(config_path),
        "report_path": str(report_path),
        "pretrained": bool(run_config["model"].get("pretrained", True)),
        "fold": run_config["training"].get("fold", 0),
    }
    if dry_run:
        return {**row, "status": "dry_run"}
    if skip_existing and report_path.exists():
        return {**row, "status": "skipped_existing", **_extract_metrics(report_path)}

    started_at = datetime.now(UTC).isoformat()
    completed = subprocess.run(
        _command_for(config_path, report_path),
        capture_output=True,
        text=True,
        check=False,
    )
    metrics = _extract_metrics(report_path)
    return {
        **row,
        **metrics,
        "status": "completed" if completed.returncode == 0 else "failed",
        "returncode": completed.returncode,
        "started_at": started_at,
        "completed_at": datetime.now(UTC).isoformat(),
        "stdout_tail": completed.stdout[-4000:],
        "stderr_tail": completed.stderr[-4000:],
    }


def _sort_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    def key(row: dict[str, Any]) -> tuple[int, float]:
        auc = row.get("auc")
        if auc is None:
            return (1, 0.0)
        return (0, -float(auc))

    return sorted(rows, key=key)


def _format_metric(value: Any) -> str:
    if value is None or value == "":
        return "n/a"
    try:
        return f"{float(value):.4f}"
    except (TypeError, ValueError):
        return str(value)


def _write_summary(
    config_path: str,
    config: dict[str, Any],
    rows: list[dict[str, Any]],
) -> dict[str, Any]:
    experiment = config.get("experiment", {})
    ranked_rows = _sort_rows(rows)
    summary = {
        "created_at": datetime.now(UTC).isoformat(),
        "config_path": config_path,
        "experiment": experiment,
        "status_counts": {
            status: sum(1 for row in rows if row.get("status") == status)
            for status in sorted({str(row.get("status")) for row in rows})
        },
        "ranked_by_auc": ranked_rows,
        "boundary": experiment.get("boundary", ""),
    }
    write_json(experiment.get("summary_json", "artifacts/reports/convnext_family_fold0_comparison.json"), summary)
    write_csv(
        experiment.get("summary_csv", "artifacts/reports/convnext_family_fold0_comparison.csv"),
        ranked_rows,
        [
            "id",
            "display_name",
            "family",
            "timm_name",
            "status",
            "auc",
            "accuracy",
            "sensitivity",
            "specificity",
            "precision",
            "f1",
            "metric_warnings",
            "epochs",
            "batch_size",
            "report_path",
            "checkpoint_path",
        ],
    )
    table_lines = [
        "| Rank | Model | Backbone | Status | AUC | Accuracy | Sensitivity | Specificity | F1 | Warnings |",
        "| ---: | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for index, row in enumerate(ranked_rows, start=1):
        rank = str(index) if row.get("auc") is not None else "-"
        warnings = row.get("metric_warnings", [])
        table_lines.append(
            "| "
            + " | ".join(
                [
                    rank,
                    str(row.get("display_name", row.get("id", ""))),
                    f"`{row.get('timm_name', '')}`",
                    str(row.get("status", "")),
                    _format_metric(row.get("auc")),
                    _format_metric(row.get("accuracy")),
                    _format_metric(row.get("sensitivity")),
                    _format_metric(row.get("specificity")),
                    _format_metric(row.get("f1")),
                    ", ".join(warnings) if warnings else "none",
                ]
            )
            + " |"
        )
    write_markdown(
        experiment.get("summary_md", "artifacts/reports/convnext_family_fold0_comparison.md"),
        "ConvNeXt Family Fold-0 Pretrained Screen",
        {
            "Boundary": str(experiment.get("boundary", "")),
            "Status Counts": json.dumps(summary["status_counts"], ensure_ascii=False, indent=2),
            "Results": "\n".join(table_lines),
        },
    )
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Train ConvNeXt/ConvNeXt V2 pretrained fold-0 screens.")
    parser.add_argument("--config", default="configs/experiments/convnext_family_fold0.yml")
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    config = load_yaml(args.config)
    experiment = config.get("experiment", {})
    output_dir = Path(experiment.get("output_dir", "artifacts/reports/convnext_family_fold0"))
    generated_config_dir = Path(
        experiment.get("generated_config_dir", output_dir / "configs")
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for model_entry in config.get("models", []):
        run_config = _merge_model_config(config, model_entry)
        row = _run_one(
            model_entry,
            run_config,
            output_dir=output_dir,
            generated_config_dir=generated_config_dir,
            skip_existing=args.skip_existing,
            dry_run=args.dry_run,
        )
        rows.append(row)
        print(json.dumps(row, ensure_ascii=False), flush=True)

    summary = _write_summary(args.config, config, rows)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    failed = [row for row in rows if row.get("status") == "failed"]
    return 1 if failed and not args.dry_run else 0


if __name__ == "__main__":
    raise SystemExit(main())
