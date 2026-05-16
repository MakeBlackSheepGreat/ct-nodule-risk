from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from src.reports.writers import write_csv

PREDICTION_COLUMNS = [
    "run_id",
    "case_id",
    "patient_id",
    "nodule_id",
    "input_path",
    "input_type",
    "label",
    "uncertainty_status",
    "status",
    "risk_probability",
    "risk_category",
    "threshold",
    "model_version",
    "warnings",
    "timing_ms",
    "resource_summary",
    "lesion_evidence_path",
    "explanation_evidence_path",
    "report_path",
    "failure_reason",
]


def prediction_row(run_id: str, manifest_row: dict[str, Any], result: dict[str, Any]) -> dict[str, Any]:
    return {
        "run_id": run_id,
        "case_id": manifest_row.get("case_id") or result.get("case_id"),
        "patient_id": manifest_row.get("patient_id", ""),
        "nodule_id": manifest_row.get("nodule_id", result.get("nodule_id") or ""),
        "input_path": manifest_row.get("input_path", ""),
        "input_type": manifest_row.get("input_type", ""),
        "label": manifest_row.get("label", ""),
        "uncertainty_status": manifest_row.get("uncertainty_status", ""),
        "status": result.get("status", ""),
        "risk_probability": result.get("risk_probability", ""),
        "risk_category": result.get("risk_category", ""),
        "threshold": result.get("threshold", ""),
        "model_version": result.get("model_version", ""),
        "warnings": json.dumps(result.get("warnings", []), ensure_ascii=False),
        "timing_ms": json.dumps(result.get("timing_ms", {}), ensure_ascii=False),
        "resource_summary": json.dumps(result.get("resource_summary", {}), ensure_ascii=False),
        "lesion_evidence_path": result.get("lesion_evidence", {}).get("path", ""),
        "explanation_evidence_path": result.get("explanation_evidence", {}).get("path", ""),
        "report_path": result.get("report_path") or "",
        "failure_reason": "" if result.get("status") == "completed" else result.get("preprocessing_summary", {}).get("reason", ""),
    }


def write_prediction_csv(path: str | Path, rows: list[dict[str, Any]]) -> Path:
    return write_csv(path, rows, PREDICTION_COLUMNS)
