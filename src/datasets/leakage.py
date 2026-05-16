from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any

from src.datasets.splits import patient_to_folds, read_csv_rows
from src.reports.writers import write_json


def choose_split_column(rows: list[dict[str, Any]]) -> str:
    if not rows:
        return "fold"
    columns = set(rows[0])
    for candidate in ("fold", "split_name", "split", "split_role"):
        if candidate in columns:
            return candidate
    raise ValueError("split CSV must include one of: fold, split_name, split, split_role")


def leakage_report(rows: list[dict[str, Any]], split_column: str | None = None) -> dict[str, Any]:
    column = split_column or choose_split_column(rows)
    mapping = patient_to_folds(rows, column)
    leaked = {patient: sorted(values) for patient, values in mapping.items() if len(values) > 1}
    split_counts = Counter(str(row.get(column, "")).strip() for row in rows if str(row.get(column, "")).strip())
    return {
        "leakage_checked": True,
        "leakage_detected": bool(leaked),
        "split_column": column,
        "row_count": len(rows),
        "patient_count": len(mapping),
        "split_counts": dict(sorted(split_counts.items())),
        "leaked_patient_count": len(leaked),
        "leaked_patients": leaked,
    }


def check_split_file(path: str | Path, output_path: str | Path | None = None) -> dict[str, Any]:
    rows = read_csv_rows(path)
    report = leakage_report(rows)
    if output_path:
        write_json(output_path, report)
    return report
