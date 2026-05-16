from __future__ import annotations

import csv
from collections import Counter
from pathlib import Path
from typing import Any

from src.utils.config import load_yaml
from src.utils.paths import ensure_dir, safe_relative_path

VOLUME_DATASET_COLUMNS = [
    "sample_id",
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
    "depth",
    "height",
    "width",
    "spacing_z_mm",
    "spacing_y_mm",
    "spacing_x_mm",
    "target_spacing_z_mm",
    "target_spacing_y_mm",
    "target_spacing_x_mm",
    "original_spacing_z_mm",
    "original_spacing_y_mm",
    "original_spacing_x_mm",
    "slice_thickness_mm",
    "mask_present",
    "mask_voxel_count",
    "coverage_status",
    "target_shape",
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


def assemble_roi_volume_dataset(
    preprocess_metadata_csv: str | Path,
    output_csv: str | Path,
    split_csv: str | Path | None = None,
) -> dict[str, Any]:
    split_by_patient = _split_map(split_csv)
    rows: list[dict[str, Any]] = []
    skipped = 0
    duplicate_paths: Counter[str] = Counter()
    bad_spacing: list[str] = []
    bad_shape: list[str] = []
    with Path(preprocess_metadata_csv).open("r", newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if (
                row.get("status") != "processed"
                or row.get("label") not in {"0", "1"}
                or row.get("coverage_status") != "covered"
                or row.get("mask_present") not in {"True", "true", "1", True}
                or int(float(row.get("mask_voxel_count") or 0)) <= 0
            ):
                skipped += 1
                continue
            spacing = (
                float(row.get("spacing_z_mm") or 0.0),
                float(row.get("spacing_y_mm") or 0.0),
                float(row.get("spacing_x_mm") or 0.0),
            )
            shape = (
                int(float(row.get("depth") or 0)),
                int(float(row.get("height") or 0)),
                int(float(row.get("width") or 0)),
            )
            if any(abs(value - 1.0) > 1e-4 for value in spacing):
                bad_spacing.append(row.get("sample_id") or row.get("nodule_id", "unknown"))
                skipped += 1
                continue
            if shape != (64, 128, 128):
                bad_shape.append(row.get("sample_id") or row.get("nodule_id", "unknown"))
                skipped += 1
                continue
            split_row = split_by_patient.get(row.get("patient_id", ""), {})
            input_path = row["npz_path"]
            duplicate_paths[input_path] += 1
            rows.append(
                {
                    "sample_id": row.get("sample_id", row["nodule_id"]),
                    "case_id": row["case_id"],
                    "patient_id": row["patient_id"],
                    "nodule_id": row["nodule_id"],
                    "input_path": input_path,
                    "preview_path": row["png_path"],
                    "input_type": "roi_volume_1mm_npz",
                    "label": row["label"],
                    "source_dataset": "LIDC-IDRI",
                    "split": split_row.get("split", split_row.get("split_name", "")),
                    "fold": split_row.get("fold", ""),
                    "depth": row.get("depth", ""),
                    "height": row.get("height", ""),
                    "width": row.get("width", ""),
                    "spacing_z_mm": row.get("spacing_z_mm", ""),
                    "spacing_y_mm": row.get("spacing_y_mm", ""),
                    "spacing_x_mm": row.get("spacing_x_mm", ""),
                    "target_spacing_z_mm": row.get("target_spacing_z_mm", row.get("spacing_z_mm", "")),
                    "target_spacing_y_mm": row.get("target_spacing_y_mm", row.get("spacing_y_mm", "")),
                    "target_spacing_x_mm": row.get("target_spacing_x_mm", row.get("spacing_x_mm", "")),
                    "original_spacing_z_mm": row.get("original_spacing_z_mm", ""),
                    "original_spacing_y_mm": row.get("original_spacing_y_mm", ""),
                    "original_spacing_x_mm": row.get("original_spacing_x_mm", ""),
                    "slice_thickness_mm": row.get("slice_thickness_mm", ""),
                    "mask_present": row.get("mask_present", ""),
                    "mask_voxel_count": row.get("mask_voxel_count", ""),
                    "coverage_status": row.get("coverage_status", ""),
                    "target_shape": f"1,{row.get('depth','')},{row.get('height','')},{row.get('width','')}",
                }
            )
    repeated = [path for path, count in duplicate_paths.items() if count > 1]
    if repeated:
        raise ValueError(f"duplicate input_path entries are not allowed: {repeated[:5]}")
    if bad_spacing:
        raise ValueError(f"non-1mm spacing rows reached formal dataset gate: {bad_spacing[:5]}")
    if bad_shape:
        raise ValueError(f"non-64x128x128 rows reached formal dataset gate: {bad_shape[:5]}")
    output = Path(output_csv)
    ensure_dir(output.parent)
    with output.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=VOLUME_DATASET_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    return {"row_count": len(rows), "skipped": skipped, "output_csv": safe_relative_path(output)}


def assemble_from_config(config_path: str | Path) -> dict[str, Any]:
    config = load_yaml(config_path)
    paths = config.get("paths", {})
    dataset = config.get("dataset", {})
    metadata_dir = Path(paths.get("metadata_dir", "data/processed/metadata"))
    preprocess_csv = Path(
        dataset.get("preprocess_metadata_csv", metadata_dir / "lidc_roi_volume_1mm_preprocessed.csv")
    )
    output_csv = Path(dataset.get("roi_volume_dataset_csv", metadata_dir / "lidc_roi_volume_1mm_dataset.csv"))
    split_csv = config.get("split", {}).get("split_csv", "data/interim/splits/lidc_patient_5fold.csv")
    return assemble_roi_volume_dataset(preprocess_csv, output_csv, split_csv=split_csv)
