from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from src.reports.writers import write_json, write_markdown


def build_final_validation_report(checks: list[dict[str, Any]]) -> dict[str, Any]:
    failures = [check for check in checks if check.get("status") != "passed"]
    return {
        "created_at": datetime.now(UTC).isoformat(),
        "status": "passed" if not failures else "failed",
        "checks": checks,
        "failure_count": len(failures),
    }


def write_final_validation(path: str | Path, checks: list[dict[str, Any]]) -> dict[str, Any]:
    report = build_final_validation_report(checks)
    write_json(path, report)
    write_markdown(
        Path(path).with_suffix(".md"),
        "Final Validation",
        {
            "Status": report["status"],
            "Checks": "\n".join(f"- {item['name']}: {item['status']}" for item in checks),
        },
    )
    return report
