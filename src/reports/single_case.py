from __future__ import annotations

from pathlib import Path
from typing import Any

from src.reports.validators import validate_single_case_report
from src.reports.writers import write_json, write_markdown
from src.utils.paths import ensure_dir
from src.utils.warnings import DISCLAIMER_TEXT


def build_single_case_report(result: dict[str, Any]) -> dict[str, Any]:
    return {
        "case_id": result.get("case_id"),
        "nodule_id": result.get("nodule_id"),
        "status": result.get("status"),
        "model_version": result.get("model_version"),
        "risk_probability": result.get("risk_probability"),
        "risk_category": result.get("risk_category"),
        "confidence": result.get("confidence"),
        "threshold": result.get("threshold"),
        "lesion_evidence": result.get("lesion_evidence", {}),
        "explanation_evidence": result.get("explanation_evidence", {}),
        "quantification": result.get("quantification", {}),
        "warnings": result.get("warnings", []),
        "disclaimer": DISCLAIMER_TEXT,
    }


def write_single_case_report(result: dict[str, Any], output_dir: str | Path = "artifacts/reports") -> str:
    case_id = result.get("case_id") or "unknown_case"
    out_dir = ensure_dir(output_dir)
    json_path = out_dir / f"single_case_{case_id}.json"
    report = build_single_case_report(result)
    errors = validate_single_case_report(report)
    if errors:
        raise ValueError(f"invalid single-case report: {errors}")
    write_json(json_path, report)
    write_markdown(
        json_path.with_suffix(".md"),
        "Single Case Report",
        {
            "Result": f"status={report['status']}\nrisk_category={report['risk_category']}",
            "Warnings": str(report["warnings"]),
            "Disclaimer": DISCLAIMER_TEXT,
        },
    )
    return str(json_path)
