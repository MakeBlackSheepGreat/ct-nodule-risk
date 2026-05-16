from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from src.preprocess.lidc_roi import crop_stack_around_roi, save_roi_outputs, window_hu
from src.utils.config import load_yaml
from src.utils.paths import ensure_dir, safe_relative_path


def _physical_to_index(image: Any, x: float, y: float, z: float) -> tuple[int, int, int]:
    index = image.TransformPhysicalPointToIndex((float(x), float(y), float(z)))
    return int(index[0]), int(index[1]), int(index[2])


def _load_mhd_hu(path: str | Path) -> tuple[np.ndarray, Any]:
    import SimpleITK as sitk

    image = sitk.ReadImage(str(path))
    array = sitk.GetArrayFromImage(image).astype(np.float32)
    return array, image


def preprocess_lndb_labeled_rois(config_path: str | Path, limit: int | None = None) -> dict[str, Any]:
    config = load_yaml(config_path)
    paths = config.get("paths", {})
    roi_cfg = config.get("roi", {})
    manifest_csv = Path(paths.get("lndb_labeled_manifest_csv", "data/interim/benchmark/lndb_labeled_manifest.csv"))
    npz_dir = Path(paths.get("output_npz_dir", "data/processed/lndb_roi_npz"))
    png_dir = Path(paths.get("output_png_dir", "data/processed/lndb_roi_png"))
    metadata_dir = ensure_dir(paths.get("metadata_dir", "data/processed/metadata"))
    metadata_csv = metadata_dir / "lndb_labeled_roi_preprocessed.csv"
    image_size = int(roi_cfg.get("image_size", 224))
    channels = int(roi_cfg.get("channels", 5))
    window_center = float(roi_cfg.get("window_center", -600))
    window_width = float(roi_cfg.get("window_width", 1500))

    with manifest_csv.open("r", newline="", encoding="utf-8") as f:
        manifest_rows = [dict(row) for row in csv.DictReader(f)]
    if limit is not None:
        manifest_rows = manifest_rows[:limit]

    cached_volume_key = ""
    cached_volume: tuple[np.ndarray, Any] | None = None
    output_rows: list[dict[str, Any]] = []
    processed = 0
    skipped = 0
    for row in manifest_rows:
        sample_id = row.get("sample_id") or row.get("nodule_id")
        npz_path = npz_dir / f"{sample_id}.npz"
        png_path = png_dir / f"{sample_id}.png"
        warnings: list[str] = []
        status = "processed"
        try:
            if row.get("label") not in {"0", "1"}:
                raise ValueError("missing_clean_binary_label")
            input_path = Path(row.get("input_path", ""))
            if not input_path.exists():
                raise FileNotFoundError(f"missing_volume:{input_path}")
            if str(input_path) != cached_volume_key or cached_volume is None:
                volume_hu, image = _load_mhd_hu(input_path)
                cached_volume = (window_hu(volume_hu, window_center, window_width), image)
                cached_volume_key = str(input_path)
            volume, sitk_image = cached_volume
            x_idx, y_idx, z_idx = _physical_to_index(sitk_image, float(row["x"]), float(row["y"]), float(row["z"]))
            roi_stack = crop_stack_around_roi(
                volume,
                center_x=x_idx,
                center_y=y_idx,
                center_z_index=z_idx,
                image_size=image_size,
                channels=channels,
            )
            metadata = {
                "case_id": row.get("case_id"),
                "patient_id": row.get("patient_id"),
                "nodule_id": row.get("nodule_id"),
                "sample_id": sample_id,
                "label": int(row["label"]),
                "label_source": row.get("label_source"),
                "source_dataset": "LDNb",
                "physical_center_xyz": [float(row["x"]), float(row["y"]), float(row["z"])],
                "index_center_zyx": [z_idx, y_idx, x_idx],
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
                "sample_id": sample_id,
                "case_id": row.get("case_id", ""),
                "patient_id": row.get("patient_id", ""),
                "nodule_id": row.get("nodule_id", ""),
                "input_path": safe_relative_path(npz_path),
                "preview_path": safe_relative_path(png_path),
                "input_type": "roi_npz",
                "label": row.get("label", ""),
                "source_dataset": "LDNb",
                "permitted_use": "external_labeled_frozen",
                "label_source": row.get("label_source", ""),
                "status": status,
                "warnings": "|".join(warnings),
            }
        )

    ensure_dir(metadata_csv.parent)
    fieldnames = [
        "sample_id",
        "case_id",
        "patient_id",
        "nodule_id",
        "input_path",
        "preview_path",
        "input_type",
        "label",
        "source_dataset",
        "permitted_use",
        "label_source",
        "status",
        "warnings",
    ]
    with metadata_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(output_rows)
    return {
        "requested": len(manifest_rows),
        "processed": processed,
        "skipped": skipped,
        "metadata_csv": safe_relative_path(metadata_csv),
        "npz_dir": safe_relative_path(npz_dir),
        "png_dir": safe_relative_path(png_dir),
    }


def npz_to_png_bytes(npz_path: str | Path) -> bytes:
    with np.load(npz_path, allow_pickle=False) as data:
        image = np.asarray(data["image"], dtype=np.float32)
    middle = image[image.shape[0] // 2]
    pil = Image.fromarray(np.uint8(np.clip(middle, 0.0, 1.0) * 255))
    import io

    buffer = io.BytesIO()
    pil.save(buffer, format="PNG")
    return buffer.getvalue()
