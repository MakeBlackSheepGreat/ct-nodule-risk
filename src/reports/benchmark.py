from __future__ import annotations

from pathlib import Path
from typing import Any

from src.metrics.classification import binary_metrics, pr_curve_points, roc_curve_points
from src.metrics.thresholds import threshold_analysis
from src.reports.failures import summarize_failures
from src.reports.figures import write_curve_json
from src.reports.writers import write_json, write_markdown


def labeled_binary_values(prediction_rows: list[dict[str, Any]]) -> tuple[list[int], list[float]]:
    y_true: list[int] = []
    y_score: list[float] = []
    for row in prediction_rows:
        label = str(row.get("label", ""))
        score = row.get("risk_probability", "")
        if label in {"0", "1"} and score != "":
            y_true.append(int(label))
            y_score.append(float(score))
    return y_true, y_score


def labeled_binary_metrics(prediction_rows: list[dict[str, Any]], threshold: float) -> dict[str, Any]:
    y_true, y_score = labeled_binary_values(prediction_rows)
    if not y_true:
        return {}
    return binary_metrics(y_true, y_score, threshold=threshold)


def build_benchmark_report(
    run_id: str,
    config_path: str,
    manifest_info: dict[str, Any],
    prediction_csv: str,
    prediction_rows: list[dict[str, Any]],
    model_version: str,
    checkpoint_info: dict[str, Any] | None = None,
) -> dict[str, Any]:
    metrics: dict[str, Any] = {}
    curves: dict[str, Any] = {}
    threshold_report: dict[str, Any] = {}
    metric_warnings: list[str] = []
    threshold = float(prediction_rows[0].get("threshold") or 0.5) if prediction_rows else 0.5
    if manifest_info.get("label_availability") == "binary":
        y_true, y_score = labeled_binary_values(prediction_rows)
        if y_true:
            metrics = binary_metrics(y_true, y_score, threshold=threshold)
            threshold_report = threshold_analysis(y_true, y_score, selected_threshold=threshold)
            curves = {"roc_points": roc_curve_points(y_true, y_score), "pr_points": pr_curve_points(y_true, y_score)}
        if not manifest_info.get("formal_metrics_allowed"):
            metric_warnings.append(manifest_info.get("metrics_blocked_reason") or "formal metrics blocked")
    return {
        "run_id": run_id,
        "config_path": config_path,
        "config_hash": manifest_info.get("config_hash", ""),
        "manifest_path": manifest_info["manifest_path"],
        "manifest_hash": manifest_info["manifest_hash"],
        "model_version": model_version,
        "checkpoint_id": manifest_info.get("checkpoint_id", "not_configured"),
        "checkpoint_info": checkpoint_info or {},
        "created_at": run_id,
        "environment_snapshot_path": "artifacts/reports/env_snapshot.json",
        "prediction_csv": prediction_csv,
        "metrics": metrics,
        "metric_warnings": metric_warnings,
        "manifest_validation": {
            "benchmark_mode": manifest_info.get("benchmark_mode", "formal"),
            "label_availability": manifest_info.get("label_availability", "none"),
            "leakage_checked": manifest_info.get("leakage_checked", False),
            "leakage_detected": manifest_info.get("leakage_detected", False),
            "formal_metrics_allowed": manifest_info.get("formal_metrics_allowed", False),
        },
        "threshold_analysis": threshold_report,
        "curves": curves,
        "confusion_matrix": metrics.get("confusion_matrix", []),
        "failure_summary": summarize_failures(prediction_rows),
        "artifact_manifest": [prediction_csv],
        "repeatability_tolerance": {"exact_fields": True, "cpu_abs": 1e-6, "gpu_abs_max": 1e-4},
    }


def write_benchmark_report(json_path: str | Path, report: dict[str, Any]) -> Path:
    output = Path(json_path)
    artifact_manifest = list(report.get("artifact_manifest", []))
    curves = report.get("curves", {})
    if curves.get("roc_points"):
        roc_path = output.with_name(output.stem + "_roc.json")
        write_curve_json(roc_path, "ROC curve", curves["roc_points"])
        artifact_manifest.append(str(roc_path))
    if curves.get("pr_points"):
        pr_path = output.with_name(output.stem + "_pr.json")
        write_curve_json(pr_path, "PR curve", curves["pr_points"])
        artifact_manifest.append(str(pr_path))
    if report.get("threshold_analysis"):
        threshold_path = output.with_name(output.stem + "_threshold_analysis.json")
        write_json(threshold_path, report["threshold_analysis"])
        artifact_manifest.append(str(threshold_path))
    report["artifact_manifest"] = artifact_manifest
    json_out = write_json(output, report)
    md_path = Path(json_path).with_suffix(".md")
    write_markdown(
        md_path,
        "Benchmark Report",
        {
            "Run": f"run_id={report['run_id']}\nmodel={report['model_version']}",
            "Mode": str(report.get("manifest_validation", {})),
            "Metrics": str(report.get("metrics", {})),
            "Metric Warnings": str(report.get("metric_warnings", [])),
            "Threshold Analysis": str(report.get("threshold_analysis", {})),
            "Failures": str(report.get("failure_summary", {})),
        },
    )
    return json_out
