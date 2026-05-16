from __future__ import annotations

import csv
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from src.utils.paths import ensure_dir


def read_csv_rows(path: str | Path) -> list[dict[str, Any]]:
    with Path(path).open("r", newline="", encoding="utf-8-sig") as f:
        return [dict(row) for row in csv.DictReader(f)]


def make_patient_folds(rows: list[dict[str, Any]], folds: int = 5, seed: int = 42) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    if folds < 2:
        raise ValueError("folds must be >= 2")
    patients = sorted({row.get("patient_id", "").strip() for row in rows if row.get("patient_id", "").strip()})
    if not patients:
        raise ValueError("patient_id is required for patient-level split generation")
    rng = random.Random(seed)
    rng.shuffle(patients)
    assignment = {patient: index % folds for index, patient in enumerate(patients)}
    output_rows: list[dict[str, Any]] = []
    for row in rows:
        patient_id = row.get("patient_id", "").strip()
        if not patient_id:
            raise ValueError("patient_id is required for every row")
        fold = assignment[patient_id]
        updated = dict(row)
        updated["fold"] = fold
        updated["split_name"] = f"fold_{fold}"
        output_rows.append(updated)
    patient_counts = Counter(assignment.values())
    row_counts = Counter(row["fold"] for row in output_rows)
    return output_rows, {
        "strategy": "patient_level_kfold",
        "folds": folds,
        "seed": seed,
        "patient_count": len(patients),
        "row_count": len(output_rows),
        "patients_per_fold": {str(k): patient_counts[k] for k in range(folds)},
        "rows_per_fold": {str(k): row_counts[k] for k in range(folds)},
    }


def write_split_csv(path: str | Path, rows: list[dict[str, Any]]) -> Path:
    output = Path(path)
    ensure_dir(output.parent)
    fieldnames: list[str] = []
    seen: set[str] = set()
    for row in rows:
        for key in row:
            if key not in seen:
                fieldnames.append(key)
                seen.add(key)
    with output.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    return output


def patient_to_folds(rows: list[dict[str, Any]], split_column: str = "fold") -> dict[str, set[str]]:
    mapping: dict[str, set[str]] = defaultdict(set)
    for row in rows:
        patient_id = str(row.get("patient_id", "")).strip()
        split_value = str(row.get(split_column, "")).strip()
        if patient_id and split_value:
            mapping[patient_id].add(split_value)
    return mapping
