from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
import traceback
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.models.paper_model_training import RouteSpec, train_paper_route, write_route_report
from src.reports.three_d_audit import build_3d_audit_report
from src.reports.writers import write_json, write_markdown
from src.utils.config import load_yaml
from src.utils.paths import ensure_dir, safe_relative_path


def _run_command(command: list[str]) -> dict[str, Any]:
    completed = subprocess.run(command, capture_output=True, text=True, check=False)
    return {
        "command": command,
        "returncode": completed.returncode,
        "stdout_tail": completed.stdout[-4000:],
        "stderr_tail": completed.stderr[-4000:],
    }


def ensure_3d_dataset(config: dict[str, Any], force: bool = False) -> dict[str, Any]:
    data = config.get("data", {})
    dataset_csv = Path(data.get("roi_3d_dataset_csv", "data/processed/metadata/lidc_roi_volume_1mm_dataset.csv"))
    preprocess_csv = Path("data/processed/metadata/lidc_roi_volume_1mm_preprocessed.csv")
    if dataset_csv.exists() and preprocess_csv.exists() and not force:
        with dataset_csv.open("r", newline="", encoding="utf-8") as f:
            row_count = sum(1 for _ in csv.DictReader(f))
        return {"status": "existing", "dataset_csv": safe_relative_path(dataset_csv), "row_count": row_count}
    preprocess_config = data.get("roi_3d_preprocess_config", "configs/preprocess/lidc_roi_3d.yml")
    dataset_config = data.get("roi_3d_dataset_config", "configs/data/lidc_roi_3d.yml")
    preprocess = _run_command(
        [
            sys.executable,
            "scripts/preprocess_lidc_3d.py",
            "--config",
            preprocess_config,
            "--output",
            "artifacts/reports/preprocess_3d_1mm_full.json",
        ]
    )
    assemble = _run_command(
        [
            sys.executable,
            "scripts/make_roi_volume_dataset.py",
            "--config",
            dataset_config,
            "--output",
            "artifacts/reports/roi_volume_1mm_dataset_full.json",
        ]
    )
    row_count = 0
    if dataset_csv.exists():
        with dataset_csv.open("r", newline="", encoding="utf-8") as f:
            row_count = sum(1 for _ in csv.DictReader(f))
    return {
        "status": "completed" if preprocess["returncode"] == 0 and assemble["returncode"] == 0 else "failed",
        "dataset_csv": safe_relative_path(dataset_csv),
        "row_count": row_count,
        "preprocess": preprocess,
        "assemble": assemble,
    }


def _route_spec(route: dict[str, Any], config: dict[str, Any]) -> RouteSpec:
    defaults = config.get("defaults", {})
    data = config.get("data", {})
    experiment = config.get("experiment", {})
    dataset_csv = Path(data.get("roi_3d_dataset_csv", "data/processed/metadata/lidc_roi_volume_1mm_dataset.csv"))
    checkpoint_dir = Path(experiment.get("checkpoint_dir", "artifacts/checkpoints/3d_models_fold0"))
    return RouteSpec(
        route_id=route["id"],
        title=route.get("title", route["id"]),
        paper_route=route.get("paper_route", route["id"]),
        task=route.get("task", "classification_3d"),
        model_family=route["model_family"],
        input_kind=route.get("input_kind", "roi_3d"),
        exactness=route.get("exactness", "local_attempt"),
        epochs=int(route.get("epochs", defaults.get("epochs", 30))),
        batch_size=int(route.get("batch_size", defaults.get("batch_size_3d", 1))),
        learning_rate=float(route.get("learning_rate", defaults.get("learning_rate", 1e-4))),
        backbone_learning_rate=(
            float(route.get("backbone_learning_rate", defaults["pretrained_backbone_learning_rate"]))
            if "pretrained_backbone_learning_rate" in defaults
            else None
        ),
        weight_decay=float(route.get("weight_decay", defaults.get("weight_decay", 1e-4))),
        warmup_epochs=int(route.get("warmup_epochs", defaults.get("warmup_epochs", 2))),
        gradient_accumulation_steps=int(
            route.get("gradient_accumulation_steps", defaults.get("gradient_accumulation_steps", 4))
        ),
        amp=bool(route.get("amp", defaults.get("amp", True))),
        seed=int(route.get("seed", defaults.get("seed", 42))),
        fold=int(route.get("fold", data.get("fold", experiment.get("fold", 0)))),
        output_dir=Path(experiment.get("output_dir", "artifacts/reports/3d_models_fold0")),
        checkpoint_dir=checkpoint_dir,
        dataset_csv=dataset_csv,
        pretrained_weights=Path(route["pretrained_weights"]) if route.get("pretrained_weights") else None,
    )


def _blocked_report(spec: RouteSpec, reason: str, status: str = "blocked") -> dict[str, Any]:
    return {
        "route_id": spec.route_id,
        "title": spec.title,
        "paper_route": spec.paper_route,
        "model_family": spec.model_family,
        "task": spec.task,
        "input_kind": spec.input_kind,
        "exactness": spec.exactness,
        "status": status,
        "created_at": datetime.now(UTC).isoformat(),
        "fold": spec.fold,
        "dataset_csv": safe_relative_path(spec.dataset_csv),
        "failure_reason": reason,
        "warnings": ["route_did_not_complete_training", "internal_lidc_fold0_not_external_lndb"],
    }


def _should_block_before_training(spec: RouteSpec) -> str | None:
    if spec.model_family == "medicalnet_resnet18":
        if not spec.pretrained_weights or not spec.pretrained_weights.exists():
            return "blocked_missing_medicalnet_pretrained_weights"
    if spec.model_family == "nnunet_v2_external":
        return "blocked_without_full_ct_supervised_segmentation_dataset"
    return None


def _metric(report: dict[str, Any], key: str) -> Any:
    validation = report.get("validation")
    if not isinstance(validation, dict):
        return None
    metrics = validation.get("metrics")
    if not isinstance(metrics, dict):
        return None
    return metrics.get(key)


def run_3d_experiment(config_path: str | Path, force_3d: bool = False, strict_audit: bool = True) -> dict[str, Any]:
    config = load_yaml(config_path)
    experiment = config.get("experiment", {})
    output_dir = ensure_dir(experiment.get("output_dir", "artifacts/reports/3d_models_fold0"))
    data_status = ensure_3d_dataset(config, force=force_3d)
    audit = build_3d_audit_report(
        preprocessed_csv="data/processed/metadata/lidc_roi_volume_1mm_preprocessed.csv",
        dataset_csv=config.get("data", {}).get("roi_3d_dataset_csv", "data/processed/metadata/lidc_roi_volume_1mm_dataset.csv"),
    )
    write_json(config.get("data", {}).get("audit_json", "artifacts/reports/three_d_data_config_audit.json"), audit)
    audit_passed = audit.get("status") == "passed_formal_3d_gate"
    rows: list[dict[str, Any]] = []
    for route in config.get("routes", []):
        spec = _route_spec(route, config)
        report_path = output_dir / f"{spec.route_id}_fold{spec.fold}.json"
        try:
            block_reason = _should_block_before_training(spec)
            if data_status.get("status") == "failed":
                report = _blocked_report(spec, "roi_3d_dataset_generation_failed")
            elif strict_audit and not audit_passed:
                report = _blocked_report(spec, "formal_3d_audit_failed")
                report["audit_status"] = audit.get("status")
                report["audit_critical_errors"] = audit.get("critical_errors", [])
            elif block_reason:
                report = _blocked_report(spec, block_reason)
            else:
                report = train_paper_route(spec)
            write_route_report(report_path, report)
        except Exception as exc:
            report = _blocked_report(spec, f"{type(exc).__name__}: {exc}", status="failed")
            report["traceback_tail"] = traceback.format_exc()[-4000:]
            write_route_report(report_path, report)
        row = {
            "route_id": spec.route_id,
            "title": spec.title,
            "paper_route": spec.paper_route,
            "task": spec.task,
            "model_family": spec.model_family,
            "status": report.get("status"),
            "fold": report.get("fold", spec.fold),
            "auc": _metric(report, "auc"),
            "accuracy": _metric(report, "accuracy"),
            "sensitivity": _metric(report, "sensitivity"),
            "specificity": _metric(report, "specificity"),
            "precision": _metric(report, "precision"),
            "f1": _metric(report, "f1"),
            "dice": report.get("validation", {}).get("dice") if isinstance(report.get("validation"), dict) else None,
            "best_epoch": report.get("best_epoch", ""),
            "best_score": report.get("best_score", ""),
            "report_path": safe_relative_path(report_path),
            "checkpoint_path": report.get("best_checkpoint_path", report.get("checkpoint_path", "")),
            "failure_reason": report.get("failure_reason", ""),
        }
        rows.append(row)
        print(json.dumps(row, ensure_ascii=False), flush=True)
    summary = {
        "created_at": datetime.now(UTC).isoformat(),
        "config_path": safe_relative_path(config_path),
        "data_status": data_status,
        "audit_status": audit.get("status"),
        "audit_critical_errors": audit.get("critical_errors", []),
        "route_count": len(rows),
        "completed_count": sum(1 for row in rows if row["status"] == "completed"),
        "failed_count": sum(1 for row in rows if row["status"] == "failed"),
        "blocked_count": sum(1 for row in rows if row["status"] == "blocked"),
        "routes": rows,
    }
    write_outputs(config, summary, rows)
    return summary


def write_outputs(config: dict[str, Any], summary: dict[str, Any], rows: list[dict[str, Any]]) -> None:
    experiment = config.get("experiment", {})
    summary_json = experiment.get("summary_json", "artifacts/reports/3d_models_fold0_comparison.json")
    summary_md = experiment.get("summary_md", "artifacts/reports/3d_models_fold0_comparison.md")
    summary_csv = Path(experiment.get("summary_csv", "artifacts/reports/3d_models_fold0_comparison.csv"))
    write_json(summary_json, summary)
    ensure_dir(summary_csv.parent)
    fieldnames = [
        "route_id",
        "title",
        "paper_route",
        "task",
        "model_family",
        "status",
        "fold",
        "auc",
        "accuracy",
        "sensitivity",
        "specificity",
        "precision",
        "f1",
        "dice",
        "best_epoch",
        "best_score",
        "report_path",
        "checkpoint_path",
        "failure_reason",
    ]
    with summary_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    lines = [
        "| Route | Status | AUC | Acc | Sens | Spec | F1 | Dice | Best | Note |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for row in rows:
        lines.append(
            "| {route_id} | {status} | {auc} | {accuracy} | {sensitivity} | {specificity} | {f1} | {dice} | {best_score} | {note} |".format(
                route_id=row["route_id"],
                status=row["status"],
                auc=_fmt(row["auc"]),
                accuracy=_fmt(row["accuracy"]),
                sensitivity=_fmt(row["sensitivity"]),
                specificity=_fmt(row["specificity"]),
                f1=_fmt(row["f1"]),
                dice=_fmt(row["dice"]),
                best_score=_fmt(row["best_score"]),
                note=(row["failure_reason"] or row["paper_route"]).replace("|", "/"),
            )
        )
    write_markdown(
        summary_md,
        "3D Models Fold 0 Comparison",
        {
            "Summary": (
                f"audit_status={summary['audit_status']}\n"
                f"route_count={summary['route_count']}\n"
                f"completed={summary['completed_count']}\n"
                f"failed={summary['failed_count']}\n"
                f"blocked={summary['blocked_count']}"
            ),
            "Routes": "\n".join(lines),
            "Boundary": (
                "Internal LIDC patient-level fold 0 only. LDNb is not used here. "
                "MedicalNet pretrained is blocked unless official pretrained weights exist locally; "
                "the random-init ResNet18 baseline is listed separately."
            ),
        },
    )


def _fmt(value: Any) -> str:
    if value is None or value == "":
        return "n/a"
    if isinstance(value, float):
        return f"{value:.4f}"
    return str(value)


def main() -> int:
    parser = argparse.ArgumentParser(description="Run formal 1mm 3D fold0 routes with audit gate.")
    parser.add_argument("--config", default="configs/experiments/3d_models_fold0.yml")
    parser.add_argument("--force-3d", action="store_true")
    parser.add_argument("--allow-failed-audit", action="store_true")
    args = parser.parse_args()
    summary = run_3d_experiment(
        args.config,
        force_3d=args.force_3d,
        strict_audit=not args.allow_failed_audit,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
