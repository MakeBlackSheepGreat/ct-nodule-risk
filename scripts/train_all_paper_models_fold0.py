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


def _load_existing_completed(report_path: Path) -> dict[str, Any] | None:
    if not report_path.exists():
        return None
    try:
        report = json.loads(report_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return None
    if report.get("status") in {"completed", "failed", "blocked"}:
        return report
    return None


def ensure_3d_dataset(config: dict[str, Any], force: bool = False) -> dict[str, Any]:
    data = config.get("data", {})
    dataset_csv = Path(data.get("roi_3d_dataset_csv", "data/processed/metadata/lidc_roi_volume_dataset.csv"))
    if dataset_csv.exists() and not force:
        try:
            with dataset_csv.open("r", newline="", encoding="utf-8") as f:
                row_count = sum(1 for _ in csv.DictReader(f))
            if row_count >= 100:
                return {"status": "existing", "dataset_csv": safe_relative_path(dataset_csv), "row_count": row_count}
        except Exception:
            pass
    preprocess_config = data.get("roi_3d_preprocess_config", "configs/preprocess/lidc_roi_3d.yml")
    dataset_config = data.get("roi_3d_dataset_config", "configs/data/lidc_roi_3d.yml")
    preprocess = _run_command(
        [
            sys.executable,
            "scripts/preprocess_lidc_3d.py",
            "--config",
            preprocess_config,
            "--output",
            "artifacts/reports/preprocess_3d_full.json",
        ]
    )
    assemble = _run_command(
        [
            sys.executable,
            "scripts/make_roi_volume_dataset.py",
            "--config",
            dataset_config,
            "--output",
            "artifacts/reports/roi_volume_dataset_full.json",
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
    input_kind = route.get("input_kind", "roi_2p5d")
    dataset_csv = data.get("roi_3d_dataset_csv") if input_kind == "roi_3d" else data.get("roi_2p5d_dataset_csv")
    batch_size = defaults.get("batch_size_3d", 1) if input_kind == "roi_3d" else defaults.get("batch_size_2d", 4)
    return RouteSpec(
        route_id=route["id"],
        title=route.get("title", route["id"]),
        paper_route=route.get("paper_route", route["id"]),
        task=route.get("task", "classification_2d"),
        model_family=route["model_family"],
        input_kind=input_kind,
        exactness=route.get("exactness", "local_attempt"),
        epochs=int(route.get("epochs", defaults.get("epochs", 20))),
        batch_size=int(route.get("batch_size", batch_size)),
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
        output_dir=Path(experiment.get("output_dir", "artifacts/reports/paper_models_fold0")),
        checkpoint_dir=Path(experiment.get("checkpoint_dir", "artifacts/checkpoints/paper_models_fold0")),
        dataset_csv=Path(dataset_csv),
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


def run_experiment(config_path: str | Path, force_3d: bool = False) -> dict[str, Any]:
    config = load_yaml(config_path)
    experiment = config.get("experiment", {})
    output_dir = ensure_dir(experiment.get("output_dir", "artifacts/reports/paper_models_fold0"))
    data_status = ensure_3d_dataset(config, force=force_3d)
    rows: list[dict[str, Any]] = []
    for route in config.get("routes", []):
        spec = _route_spec(route, config)
        report_path = output_dir / f"{spec.route_id}_fold{spec.fold}.json"
        existing = _load_existing_completed(report_path)
        if existing is not None:
            report = existing
            report.setdefault("warnings", []).append("reused_existing_terminal_report")
        else:
            try:
                if spec.input_kind == "roi_3d" and data_status.get("status") == "failed":
                    report = _blocked_report(spec, "roi_3d_dataset_generation_failed")
                elif spec.task == "detection_proxy":
                    report = _blocked_report(
                        spec,
                        "detection labels and FROC-ready full CT candidate annotations are not available; weak ROI masks are insufficient for LN-DETR exact training",
                    )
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
            "input_kind": spec.input_kind,
            "exactness": spec.exactness,
            "status": report.get("status"),
            "fold": report.get("fold", spec.fold),
            "auc": _metric(report, "auc"),
            "accuracy": _metric(report, "accuracy"),
            "sensitivity": _metric(report, "sensitivity"),
            "specificity": _metric(report, "specificity"),
            "f1": _metric(report, "f1"),
            "proxy_dice": report.get("validation", {}).get("proxy_dice") if isinstance(report.get("validation"), dict) else None,
            "report_path": safe_relative_path(report_path),
            "checkpoint_path": report.get("checkpoint_path", ""),
            "failure_reason": report.get("failure_reason", ""),
        }
        rows.append(row)
        print(json.dumps(row, ensure_ascii=False), flush=True)
    summary = {
        "created_at": datetime.now(UTC).isoformat(),
        "config_path": safe_relative_path(config_path),
        "data_status": data_status,
        "route_count": len(rows),
        "completed_count": sum(1 for row in rows if row["status"] == "completed"),
        "failed_count": sum(1 for row in rows if row["status"] == "failed"),
        "blocked_count": sum(1 for row in rows if row["status"] == "blocked"),
        "routes": rows,
    }
    write_outputs(config, summary, rows)
    return summary


def _metric(report: dict[str, Any], key: str) -> Any:
    validation = report.get("validation")
    if not isinstance(validation, dict):
        return None
    metrics = validation.get("metrics")
    if not isinstance(metrics, dict):
        return None
    return metrics.get(key)


def write_outputs(config: dict[str, Any], summary: dict[str, Any], rows: list[dict[str, Any]]) -> None:
    experiment = config.get("experiment", {})
    summary_json = experiment.get("summary_json", "artifacts/reports/paper_models_fold0_comparison.json")
    summary_md = experiment.get("summary_md", "artifacts/reports/paper_models_fold0_comparison.md")
    summary_csv = Path(experiment.get("summary_csv", "artifacts/reports/paper_models_fold0_comparison.csv"))
    write_json(summary_json, summary)
    ensure_dir(summary_csv.parent)
    with summary_csv.open("w", newline="", encoding="utf-8") as f:
        fieldnames = [
            "route_id",
            "title",
            "status",
            "fold",
            "paper_route",
            "task",
            "model_family",
            "input_kind",
            "exactness",
            "auc",
            "accuracy",
            "sensitivity",
            "specificity",
            "f1",
            "proxy_dice",
            "report_path",
            "checkpoint_path",
            "failure_reason",
        ]
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    lines = [
        "| Route | Status | AUC | Accuracy | F1 | Proxy Dice | Note |",
        "| --- | --- | ---: | ---: | ---: | ---: | --- |",
    ]
    for row in rows:
        lines.append(
            "| {route_id} | {status} | {auc} | {accuracy} | {f1} | {proxy_dice} | {note} |".format(
                route_id=row["route_id"],
                status=row["status"],
                auc=_fmt(row["auc"]),
                accuracy=_fmt(row["accuracy"]),
                f1=_fmt(row["f1"]),
                proxy_dice=_fmt(row["proxy_dice"]),
                note=(row["failure_reason"] or row["exactness"]).replace("|", "/"),
            )
        )
    write_markdown(
        summary_md,
        "15 Paper Model Fold 0 Comparison",
        {
            "Summary": (
                f"route_count={summary['route_count']}\n"
                f"completed={summary['completed_count']}\n"
                f"failed={summary['failed_count']}\n"
                f"blocked={summary['blocked_count']}"
            ),
            "Routes": "\n".join(lines),
            "Boundary": "Internal LIDC patient-level fold 0 only. These are not frozen LDNb external validation results.",
        },
    )


def _fmt(value: Any) -> str:
    if value is None or value == "":
        return "n/a"
    if isinstance(value, float):
        return f"{value:.4f}"
    return str(value)


def main() -> int:
    parser = argparse.ArgumentParser(description="Run all paper-model fold-0 routes and preserve terminal reports.")
    parser.add_argument("--config", default="configs/experiments/all_paper_models_fold0.yml")
    parser.add_argument("--force-3d", action="store_true")
    args = parser.parse_args()
    summary = run_experiment(args.config, force_3d=args.force_3d)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
