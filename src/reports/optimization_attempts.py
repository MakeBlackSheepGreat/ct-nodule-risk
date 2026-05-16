from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from src.reports.writers import write_json


def rejected_candidate(
    name: str,
    reason: str,
    evidence: dict[str, Any] | None = None,
    next_review_gate: str = "formal benchmark improvement required",
) -> dict[str, Any]:
    return {
        "name": name,
        "status": "rejected",
        "reason": reason,
        "evidence": evidence or {},
        "next_review_gate": next_review_gate,
        "recorded_at": datetime.now(UTC).isoformat(),
    }


def write_rejected_candidates(path: str | Path, candidates: list[dict[str, Any]]) -> Path:
    return write_json(path, {"rejected_candidates": candidates})
