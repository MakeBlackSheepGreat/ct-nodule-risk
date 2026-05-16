from __future__ import annotations

from typing import Any

from src.utils.warnings import DISCLAIMER_TEXT

SINGLE_CASE_REQUIRED_FIELDS = {
    "case_id",
    "status",
    "model_version",
    "risk_category",
    "warnings",
    "disclaimer",
}


def validate_single_case_report(report: dict[str, Any]) -> list[str]:
    errors: list[str] = []
    missing = sorted(SINGLE_CASE_REQUIRED_FIELDS - set(report))
    if missing:
        errors.append(f"missing fields: {missing}")
    if report.get("disclaimer") != DISCLAIMER_TEXT:
        errors.append("fixed disclaimer missing or modified")
    if not isinstance(report.get("warnings", []), list):
        errors.append("warnings must be a list")
    return errors
