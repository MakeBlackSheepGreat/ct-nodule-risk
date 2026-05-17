from __future__ import annotations

import csv
import json
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from src.datasets.lidc_annotations import LIDC_NS, text_or_none
from src.utils.config import load_yaml
from src.utils.paths import ensure_dir, safe_relative_path


@dataclass(frozen=True)
class SliceRecord:
    path: Path
    instance_number: int
    z_position: float
    sop_instance_uid: str | None = None
    slope: float = 1.0
    intercept: float = 0.0
    pixel_spacing: tuple[float, float] | None = None
    slice_thickness: float | None = None


def window_hu(array: np.ndarray, center: float = -600.0, width: float = 1500.0) -> np.ndarray:
    low = center - width / 2.0
    high = center + width / 2.0
    clipped = np.clip(array, low, high)
    return ((clipped - low) / (high - low)).astype(np.float32)


def sort_slice_records(records: list[SliceRecord]) -> list[SliceRecord]:
    return sorted(records, key=lambda item: (item.z_position, item.instance_number, item.path.name))


def crop_stack_around_roi(
    volume: np.ndarray,
    center_x: float,
    center_y: float,
    center_z_index: int,
    image_size: int,
    channels: int,
) -> np.ndarray:
    if volume.ndim != 3:
        raise ValueError("volume must be z,y,x")
    half = image_size // 2
    y_center = int(round(center_y))
    x_center = int(round(center_x))
    padded = np.pad(volume, ((0, 0), (half, half), (half, half)), mode="edge")
    y0 = y_center
    x0 = x_center
    z_offsets = [index - channels // 2 for index in range(channels)]
    slices = []
    for offset in z_offsets:
        z_index = min(max(center_z_index + offset, 0), volume.shape[0] - 1)
        crop = padded[z_index, y0 : y0 + image_size, x0 : x0 + image_size]
        if crop.shape != (image_size, image_size):
            crop = np.asarray(Image.fromarray(crop).resize((image_size, image_size)))
        slices.append(crop)
    return np.stack(slices, axis=0).astype(np.float32)


def save_roi_outputs(npz_path: str | Path, png_path: str | Path, roi_stack: np.ndarray, metadata: dict[str, Any]) -> None:
    npz_out = Path(npz_path)
    png_out = Path(png_path)
    ensure_dir(npz_out.parent)
    ensure_dir(png_out.parent)
    np.savez_compressed(npz_out, image=roi_stack.astype(np.float32), metadata=json.dumps(metadata, ensure_ascii=False))
    middle = roi_stack[roi_stack.shape[0] // 2]
    image = Image.fromarray(np.uint8(np.clip(middle, 0.0, 1.0) * 255))
    image.save(png_out)


def parse_series_uid_from_xml(xml_path: str | Path) -> str | None:
    path = Path(xml_path)
    if not path.exists():
        return None
    root = ET.parse(path).getroot()
    header = root.find("lidc:ResponseHeader", LIDC_NS)
    return text_or_none(header.find("lidc:SeriesInstanceUid", LIDC_NS) if header is not None else None)


def series_path_map(metadata_csv: str | Path, source_root: str | Path) -> dict[str, Path]:
    metadata = Path(metadata_csv)
    root = Path(source_root)
    if not metadata.exists():
        return {}
    mapping: dict[str, Path] = {}
    with metadata.open("r", newline="", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            patient = row.get("PatientID") or ""
            study = row.get("StudyInstanceUID") or ""
            series = row.get("SeriesInstanceUID") or ""
            if patient and study and series:
                mapping[series] = root / "lidc_idri" / patient / study / series
    return mapping


def _dicom_slice_records(series_dir: Path) -> list[SliceRecord]:
    import pydicom

    records: list[SliceRecord] = []
    for path in sorted(series_dir.rglob("*.dcm")):
        ds = pydicom.dcmread(path, stop_before_pixels=True, force=True)
        z_position = None
        image_position = getattr(ds, "ImagePositionPatient", None)
        if image_position is not None and len(image_position) >= 3:
            z_position = float(image_position[2])
        if z_position is None:
            z_position = float(getattr(ds, "SliceLocation", getattr(ds, "InstanceNumber", 0)))
        spacing = getattr(ds, "PixelSpacing", None)
        records.append(
            SliceRecord(
                path=path,
                instance_number=int(getattr(ds, "InstanceNumber", 0)),
                z_position=z_position,
                sop_instance_uid=str(getattr(ds, "SOPInstanceUID", "")) or None,
                slope=float(getattr(ds, "RescaleSlope", 1.0)),
                intercept=float(getattr(ds, "RescaleIntercept", 0.0)),
                pixel_spacing=(float(spacing[0]), float(spacing[1])) if spacing is not None else None,
                slice_thickness=float(getattr(ds, "SliceThickness", 0.0) or 0.0),
            )
        )
    return sort_slice_records(records)


def load_dicom_volume(series_dir: str | Path) -> tuple[np.ndarray, list[SliceRecord]]:
    import pydicom

    records = _dicom_slice_records(Path(series_dir))
    if not records:
        raise FileNotFoundError(f"no DICOM slices found under {series_dir}")
    arrays = []
    for record in records:
        ds = pydicom.dcmread(record.path, force=True)
        pixels = ds.pixel_array.astype(np.float32)
        arrays.append(pixels * record.slope + record.intercept)
    return np.stack(arrays, axis=0).astype(np.float32), records


def nearest_slice_index(records: list[SliceRecord], z_value: float | None) -> int:
    if not records or z_value is None:
        return 0
    return min(range(len(records)), key=lambda index: abs(records[index].z_position - float(z_value)))


def preprocess_lidc_rois(config_path: str | Path, limit: int | None = None) -> dict[str, Any]:
    config = load_yaml(config_path)
    paths = config.get("paths", {})
    roi_cfg = config.get("roi", {})
    source_root = Path(paths.get("source_root", "LIDC-IDRI"))
    annotations_csv = Path(paths.get("annotations_csv", "data/interim/annotations/lidc_nodules.csv"))
    npz_dir = Path(paths.get("output_npz_dir", "data/processed/roi_npz"))
    png_dir = Path(paths.get("output_png_dir", "data/processed/roi_png"))
    metadata_dir = ensure_dir(paths.get("metadata_dir", "data/processed/metadata"))
    metadata_csv = Path(config.get("dataset", {}).get("metadata_csv", source_root / "metadata" / "metadata.csv"))
    series_map = series_path_map(metadata_csv, source_root)
    image_size = int(roi_cfg.get("image_size", 224))
    channels = int(roi_cfg.get("channels", 5))
    window_center = float(roi_cfg.get("window_center", -600))
    window_width = float(roi_cfg.get("window_width", 1500))

    rows: list[dict[str, str]] = []
    with annotations_csv.open("r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if row.get("binary_label") not in {"0", "1"}:
                continue
            source_xml = Path(row.get("source_xml", ""))
            if not source_xml.is_absolute():
                source_xml = Path.cwd() / source_xml
            row["_series_uid"] = parse_series_uid_from_xml(source_xml) or ""
            rows.append(row)
            if limit is not None and len(rows) >= limit:
                break

    output_rows: list[dict[str, Any]] = []
    processed = 0
    skipped = 0
    rows_by_series: dict[str, list[dict[str, str]]] = {}
    for row in rows:
        rows_by_series.setdefault(row.get("_series_uid", ""), []).append(row)

    for series_uid, series_rows in rows_by_series.items():
        series_dir = series_map.get(series_uid, Path())
        try:
            volume_hu, records = load_dicom_volume(series_dir)
            windowed = window_hu(volume_hu, center=window_center, width=window_width)
        except Exception as exc:
            for row in series_rows:
                skipped += 1
                npz_path = npz_dir / f"{row['nodule_id']}.npz"
                png_path = png_dir / f"{row['nodule_id']}.png"
                output_rows.append(
                    {
                        "case_id": row["case_id"],
                        "patient_id": row["patient_id"],
                        "nodule_id": row["nodule_id"],
                        "label": row.get("binary_label", ""),
                        "npz_path": safe_relative_path(npz_path),
                        "png_path": safe_relative_path(png_path),
                        "status": "skipped",
                        "warnings": str(exc),
                    }
                )
            continue

        for row in series_rows:
            warnings: list[str] = []
            status = "processed"
            npz_path = npz_dir / f"{row['nodule_id']}.npz"
            png_path = png_dir / f"{row['nodule_id']}.png"
            try:
                z_index = nearest_slice_index(records, float(row["center_z"]) if row.get("center_z") else None)
                roi_stack = crop_stack_around_roi(
                    windowed,
                    center_x=float(row["center_x"]),
                    center_y=float(row["center_y"]),
                    center_z_index=z_index,
                    image_size=image_size,
                    channels=channels,
                )
                metadata = {
                    "case_id": row["case_id"],
                    "patient_id": row["patient_id"],
                    "nodule_id": row["nodule_id"],
                    "label": int(row["binary_label"]),
                    "series_uid_present": bool(series_uid),
                    "slice_index": z_index,
                    "window_center": window_center,
                    "window_width": window_width,
                }
                save_roi_outputs(npz_path, png_path, roi_stack, metadata)
                processed += 1
            except Exception as exc:
                status = "skipped"
                skipped += 1
                warnings.append(str(exc))
            output_rows.append(
                {
                    "case_id": row["case_id"],
                    "patient_id": row["patient_id"],
                    "nodule_id": row["nodule_id"],
                    "label": row.get("binary_label", ""),
                    "npz_path": safe_relative_path(npz_path),
                    "png_path": safe_relative_path(png_path),
                    "status": status,
                    "warnings": "|".join(warnings),
                }
            )

    metadata_path = metadata_dir / "lidc_roi_preprocessed.csv"
    with metadata_path.open("w", newline="", encoding="utf-8") as f:
        fieldnames = ["case_id", "patient_id", "nodule_id", "label", "npz_path", "png_path", "status", "warnings"]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(output_rows)
    return {
        "requested": len(rows),
        "processed": processed,
        "skipped": skipped,
        "metadata_csv": safe_relative_path(metadata_path),
    }
