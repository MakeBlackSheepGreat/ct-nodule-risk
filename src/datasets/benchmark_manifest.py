from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

from src.utils.config import stable_hash_text

REQUIRED_COLUMNS = {"case_id", "input_path", "input_type"}


def read_manifest(path: str | Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    p = Path(path)
    rows: list[dict[str, Any]] = []
    with p.open("r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        missing = REQUIRED_COLUMNS - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"manifest missing columns: {sorted(missing)}")
        for index, row in enumerate(reader):
            row["_manifest_index"] = index
            rows.append(dict(row))
    text = p.read_text(encoding="utf-8")
    labels = [r.get("label", "") for r in rows]
    label_availability = "binary" if any(v in {"0", "1"} for v in labels) else "none"
    benchmark_modes = {str(r.get("benchmark_mode", "")).strip().lower() for r in rows if r.get("benchmark_mode")}
    benchmark_mode = "smoke" if "smoke" in benchmark_modes else "formal"
    truthy = {"true", "1", "yes"}
    leakage_checked_values = {str(r.get("leakage_checked", "")).strip().lower() for r in rows}
    leakage_detected_values = {str(r.get("leakage_detected", "")).strip().lower() for r in rows}
    leakage_checked = bool(leakage_checked_values & truthy)
    leakage_detected = bool(leakage_detected_values & truthy)
    formal_metrics_allowed = (
        label_availability != "binary" or (benchmark_mode == "formal" and leakage_checked and not leakage_detected)
    )
    metrics_blocked_reason = ""
    if label_availability == "binary" and not formal_metrics_allowed:
        metrics_blocked_reason = (
            "smoke manifest metrics are not formal"
            if benchmark_mode == "smoke"
            else "formal labeled metrics require leakage_checked=true and leakage_detected=false"
        )
    return rows, {
        "manifest_path": str(p),
        "manifest_hash": stable_hash_text(text)[:16],
        "row_count": len(rows),
        "benchmark_mode": benchmark_mode,
        "label_availability": label_availability,
        "leakage_checked": leakage_checked,
        "leakage_detected": leakage_detected,
        "formal_metrics_allowed": formal_metrics_allowed,
        "metrics_blocked_reason": metrics_blocked_reason,
    }
