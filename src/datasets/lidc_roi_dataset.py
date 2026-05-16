from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

from src.utils.config import load_yaml
from src.utils.paths import ensure_dir, safe_relative_path

DATASET_COLUMNS = [
    "case_id",
    "patient_id",
    "nodule_id",
    "input_path",
    "preview_path",
    "input_type",
    "label",
    "source_dataset",
    "split",
    "fold",
]


def _split_map(split_csv: str | Path | None) -> dict[str, dict[str, str]]:
    if not split_csv or not Path(split_csv).exists():
        return {}
    mapping: dict[str, dict[str, str]] = {}
    with Path(split_csv).open("r", newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            patient_id = row.get("patient_id") or row.get("patient") or ""
            if patient_id:
                mapping[patient_id] = row
    return mapping


def assemble_roi_dataset(
    preprocess_metadata_csv: str | Path,
    output_csv: str | Path,
    split_csv: str | Path | None = None,
) -> dict[str, Any]:
    split_by_patient = _split_map(split_csv)
    rows: list[dict[str, Any]] = []
    skipped = 0
    with Path(preprocess_metadata_csv).open("r", newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row.get("status") != "processed" or row.get("label") not in {"0", "1"}:
                skipped += 1
                continue
            split_row = split_by_patient.get(row.get("patient_id", ""), {})
            rows.append(
                {
                    "case_id": row["case_id"],
                    "patient_id": row["patient_id"],
                    "nodule_id": row["nodule_id"],
                    "input_path": row["npz_path"],
                    "preview_path": row["png_path"],
                    "input_type": "roi_npz",
                    "label": row["label"],
                    "source_dataset": "LIDC-IDRI",
                    "split": split_row.get("split", ""),
                    "fold": split_row.get("fold", ""),
                }
            )
    output = Path(output_csv)
    ensure_dir(output.parent)
    with output.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=DATASET_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    return {"row_count": len(rows), "skipped": skipped, "output_csv": safe_relative_path(output)}


def assemble_from_config(config_path: str | Path) -> dict[str, Any]:
    config = load_yaml(config_path)
    paths = config.get("paths", {})
    metadata_dir = Path(paths.get("metadata_dir", "data/processed/metadata"))
    preprocess_csv = metadata_dir / "lidc_roi_preprocessed.csv"
    output_csv = metadata_dir / "lidc_roi_dataset.csv"
    split_csv = config.get("split", {}).get("split_csv", "data/interim/splits/lidc_patient_5fold.csv")
    return assemble_roi_dataset(preprocess_csv, output_csv, split_csv=split_csv)
