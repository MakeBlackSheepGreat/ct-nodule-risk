from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

from src.utils.schemas import DemoCasePackage


def load_demo_cases(path: str | Path) -> DemoCasePackage:
    p = Path(path)
    cases: list[dict[str, Any]] = []
    with p.open("r", newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            row["allowed_for_release"] = str(row.get("allowed_for_release", "")).lower() in {"1", "true", "yes"}
            cases.append(row)
    return DemoCasePackage(
        package_id=p.stem,
        case_list=cases,
        preview_assets=[row["input_path"] for row in cases if row.get("input_path")],
        expected_status="completed",
        expected_fields=["risk_probability", "risk_category", "warnings", "disclaimer_shown"],
        allowed_for_release=all(bool(row.get("allowed_for_release")) for row in cases),
    )
