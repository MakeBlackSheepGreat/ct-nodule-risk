from __future__ import annotations

from collections import Counter
from typing import Any


def summarize_failures(prediction_rows: list[dict[str, Any]]) -> dict[str, Any]:
    statuses = Counter(row.get("status", "") for row in prediction_rows)
    failures = [row for row in prediction_rows if row.get("status") != "completed"]
    failed_case_ids = [row.get("case_id") for row in failures if row.get("case_id")]
    unique_failed_case_ids = sorted(set(failed_case_ids))
    return {
        "status_counts": dict(statuses),
        "failed_count": len(failures),
        "failed_case_count": len(unique_failed_case_ids),
        "failed_case_ids_sample": unique_failed_case_ids[:50],
        "failed_case_ids_truncated": len(unique_failed_case_ids) > 50,
    }
