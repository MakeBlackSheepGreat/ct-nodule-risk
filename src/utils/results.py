from __future__ import annotations

from typing import Any

REPORT_CRITICAL_FIELDS = [
    "status",
    "case_id",
    "model_version",
    "risk_probability",
    "risk_category",
    "threshold",
    "preprocessing_summary",
    "warnings",
]


def comparable_prediction_fields(result: dict[str, Any]) -> dict[str, Any]:
    return {field: result.get(field) for field in REPORT_CRITICAL_FIELDS}


def compare_prediction_results(
    left: dict[str, Any],
    right: dict[str, Any],
    tolerance: float = 1e-6,
) -> dict[str, Any]:
    differences: dict[str, Any] = {}
    left_fields = comparable_prediction_fields(left)
    right_fields = comparable_prediction_fields(right)
    for field in REPORT_CRITICAL_FIELDS:
        left_value = left_fields.get(field)
        right_value = right_fields.get(field)
        if field == "risk_probability" and left_value is not None and right_value is not None:
            if abs(float(left_value) - float(right_value)) > tolerance:
                differences[field] = {"left": left_value, "right": right_value}
        elif left_value != right_value:
            differences[field] = {"left": left_value, "right": right_value}
    return {"matches": not differences, "differences": differences}
