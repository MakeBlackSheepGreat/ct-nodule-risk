from __future__ import annotations

import csv
import json
import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

from src.datasets.lidc_annotations import LIDC_NS, text_or_none
from src.preprocess.lidc_roi import (
    SliceRecord,
    load_dicom_volume,
    nearest_slice_index,
    parse_series_uid_from_xml,
    series_path_map,
    window_hu,
)
from src.utils.config import load_yaml
from src.utils.paths import ensure_dir, safe_relative_path


def crop_volume_around_roi(
    volume: np.ndarray,
    center_x: float,
    center_y: float,
    center_z_index: int,
    patch_depth: int,
    patch_height: int,
    patch_width: int,
) -> np.ndarray:
    if volume.ndim != 3:
        raise ValueError("volume must be z,y,x")
    if min(patch_depth, patch_height, patch_width) <= 0:
        raise ValueError("patch dimensions must be positive")

    half_z = patch_depth // 2
    half_y = patch_height // 2
    half_x = patch_width // 2
    z_center = int(round(center_z_index))
    y_center = int(round(center_y))
    x_center = int(round(center_x))
    padded = np.pad(
        volume,
        ((half_z, half_z), (half_y, half_y), (half_x, half_x)),
        mode="edge",
    )
    z0 = z_center
    y0 = y_center
    x0 = x_center
    crop = padded[z0 : z0 + patch_depth, y0 : y0 + patch_height, x0 : x0 + patch_width]
    if crop.shape != (patch_depth, patch_height, patch_width):
        raise ValueError(f"unexpected 3D crop shape: {crop.shape}")
    return crop[None, ...].astype(np.float32)


def spacing_summary(records: list[SliceRecord]) -> dict[str, float | None]:
    if not records:
        return {"spacing_z_mm": None, "spacing_y_mm": None, "spacing_x_mm": None, "slice_thickness_mm": None}
    z_positions = np.asarray([record.z_position for record in records], dtype=np.float32)
    z_diffs = np.diff(np.sort(z_positions))
    positive_diffs = z_diffs[z_diffs > 0]
    pixel_spacing = next((record.pixel_spacing for record in records if record.pixel_spacing), None)
    slice_thickness = next((record.slice_thickness for record in records if record.slice_thickness), None)
    return {
        "spacing_z_mm": float(np.median(positive_diffs)) if positive_diffs.size else None,
        "spacing_y_mm": float(pixel_spacing[0]) if pixel_spacing else None,
        "spacing_x_mm": float(pixel_spacing[1]) if pixel_spacing else None,
        "slice_thickness_mm": float(slice_thickness) if slice_thickness else None,
    }


def _target_spacing_tuple(value: list[float] | tuple[float, ...]) -> tuple[float, float, float]:
    if len(value) != 3:
        raise ValueError("target_spacing_mm must be [z,y,x]")
    return float(value[0]), float(value[1]), float(value[2])


def resample_volume_to_spacing(
    volume: np.ndarray,
    original_spacing: tuple[float, float, float],
    target_spacing: tuple[float, float, float],
    is_mask: bool = False,
) -> np.ndarray:
    if volume.ndim != 3:
        raise ValueError("volume must be z,y,x")
    try:
        import scipy.ndimage as ndi
    except Exception as exc:  # pragma: no cover - dependency is expected in PN-RISK via scipy/skimage stack
        raise RuntimeError("scipy is required for 3D spacing resampling") from exc
    zoom = tuple(original_spacing[i] / target_spacing[i] for i in range(3))
    order = 0 if is_mask else 1
    resampled = ndi.zoom(volume, zoom=zoom, order=order)
    if is_mask:
        return (resampled >= 0.5).astype(np.uint8)
    return resampled.astype(np.float32)


def _series_geometry(records: list[SliceRecord]) -> dict[str, Any]:
    spacing = spacing_summary(records)
    if any(spacing[key] in {None, 0.0} for key in ["spacing_z_mm", "spacing_y_mm", "spacing_x_mm"]):
        raise ValueError(f"missing spacing metadata: {spacing}")
    return {
        "origin_z": float(records[0].z_position),
        "original_spacing": (
            float(spacing["spacing_z_mm"]),
            float(spacing["spacing_y_mm"]),
            float(spacing["spacing_x_mm"]),
        ),
        "spacing": spacing,
    }


def _load_sitk_volume(series_dir: str | Path) -> tuple[np.ndarray, dict[str, Any]]:
    """Read a DICOM series with SimpleITK and preserve physical geometry metadata."""
    try:
        import SimpleITK as sitk
    except Exception as exc:  # pragma: no cover - dependency is required by project env
        raise RuntimeError("SimpleITK is required for formal 3D DICOM loading") from exc

    directory = str(series_dir)
    reader = sitk.ImageSeriesReader()
    series_ids = reader.GetGDCMSeriesIDs(directory)
    if not series_ids:
        raise FileNotFoundError(f"no SimpleITK-readable DICOM series under {series_dir}")
    file_names = reader.GetGDCMSeriesFileNames(directory, series_ids[0])
    if not file_names:
        raise FileNotFoundError(f"no DICOM slices found under {series_dir}")
    reader.SetFileNames(file_names)
    image = reader.Execute()
    array = sitk.GetArrayFromImage(image).astype(np.float32)
    spacing_xyz = image.GetSpacing()
    origin_xyz = image.GetOrigin()
    direction = image.GetDirection()
    return array, {
        "reader": "SimpleITK.ImageSeriesReader",
        "series_id": series_ids[0],
        "file_count": len(file_names),
        "origin_xyz": [float(value) for value in origin_xyz],
        "spacing_xyz": [float(value) for value in spacing_xyz],
        "direction": [float(value) for value in direction],
        "shape_zyx": list(array.shape),
    }


def _world_z_to_index(z_value: float, origin_z: float, spacing_z: float) -> float:
    return (float(z_value) - float(origin_z)) / float(spacing_z)


def _original_to_target_index(
    z_value: float,
    y_value: float,
    x_value: float,
    geometry: dict[str, Any],
    target_spacing: tuple[float, float, float],
) -> tuple[float, float, float]:
    original_spacing = geometry["original_spacing"]
    z_original = _world_z_to_index(z_value, geometry["origin_z"], original_spacing[0])
    return (
        z_original * original_spacing[0] / target_spacing[0],
        float(y_value) * original_spacing[1] / target_spacing[1],
        float(x_value) * original_spacing[2] / target_spacing[2],
    )


def _load_roi_points_by_nodule(xml_path: str | Path) -> dict[str, list[dict[str, Any]]]:
    path = Path(xml_path)
    root = ET.parse(path).getroot()
    output: dict[str, list[dict[str, Any]]] = {}
    for reader_index, session in enumerate(root.findall("lidc:readingSession", LIDC_NS), start=1):
        for nodule in session.findall("lidc:unblindedReadNodule", LIDC_NS):
            raw_id = text_or_none(nodule.find("lidc:noduleID", LIDC_NS)) or "unknown"
            roi_slices = []
            for roi in nodule.findall("lidc:roi", LIDC_NS):
                z_text = text_or_none(roi.find("lidc:imageZposition", LIDC_NS))
                points = []
                for point in roi.findall("lidc:edgeMap", LIDC_NS):
                    x_text = text_or_none(point.find("lidc:xCoord", LIDC_NS))
                    y_text = text_or_none(point.find("lidc:yCoord", LIDC_NS))
                    if x_text is not None and y_text is not None:
                        points.append((float(x_text), float(y_text)))
                if z_text is not None and points:
                    roi_slices.append({"z": float(z_text), "points": points})
            output[f"r{reader_index}_n{raw_id}"] = roi_slices
            output.setdefault(raw_id, roi_slices)
    return output


def _rasterize_polygon(height: int, width: int, points: list[tuple[float, float]]) -> np.ndarray:
    image = Image.new("L", (width, height), 0)
    ImageDraw.Draw(image).polygon([(float(x), float(y)) for x, y in points], outline=1, fill=1)
    return np.asarray(image, dtype=np.uint8)


def contour_mask_from_annotation(
    roi_slices: list[dict[str, Any]],
    original_shape: tuple[int, int, int],
    records: list[SliceRecord],
) -> np.ndarray:
    mask = np.zeros(original_shape, dtype=np.uint8)
    for item in roi_slices:
        z_index = nearest_slice_index(records, float(item["z"]))
        mask[z_index] = np.maximum(mask[z_index], _rasterize_polygon(original_shape[1], original_shape[2], item["points"]))
    return mask


def _crop_bounds(center: tuple[float, float, float], patch_shape: tuple[int, int, int]) -> tuple[int, int, int, int, int, int]:
    zc, yc, xc = center
    depth, height, width = patch_shape
    z0 = int(round(zc)) - depth // 2
    y0 = int(round(yc)) - height // 2
    x0 = int(round(xc)) - width // 2
    return z0, z0 + depth, y0, y0 + height, x0, x0 + width


def _crop_with_padding(
    array: np.ndarray,
    bounds: tuple[int, int, int, int, int, int],
    patch_shape: tuple[int, int, int],
    mode: str = "edge",
) -> np.ndarray:
    z0, z1, y0, y1, x0, x1 = bounds
    depth, height, width = patch_shape
    pad_before = (max(0, -z0), max(0, -y0), max(0, -x0))
    pad_after = (max(0, z1 - array.shape[0]), max(0, y1 - array.shape[1]), max(0, x1 - array.shape[2]))
    if any(pad_before) or any(pad_after):
        if mode == "constant":
            padded = np.pad(
                array,
                tuple((pad_before[i], pad_after[i]) for i in range(3)),
                mode="constant",
                constant_values=0,
            )
        else:
            padded = np.pad(array, tuple((pad_before[i], pad_after[i]) for i in range(3)), mode="edge")
        z0 += pad_before[0]
        z1 += pad_before[0]
        y0 += pad_before[1]
        y1 += pad_before[1]
        x0 += pad_before[2]
        x1 += pad_before[2]
    else:
        padded = array
    crop = padded[z0:z1, y0:y1, x0:x1]
    if crop.shape != patch_shape:
        raise ValueError(f"unexpected crop shape {crop.shape}, expected {patch_shape}")
    return crop


def _coverage_status(mask_crop: np.ndarray, mask_full: np.ndarray) -> tuple[str, int, int]:
    crop_count = int(mask_crop.sum())
    full_count = int(mask_full.sum())
    if full_count <= 0:
        return "mask_empty", crop_count, full_count
    if crop_count < full_count:
        return "mask_outside_patch", crop_count, full_count
    return "covered", crop_count, full_count


def _dedupe_clean_rows(rows: list[dict[str, str]]) -> tuple[list[dict[str, str]], dict[str, Any]]:
    grouped: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        grouped[row["nodule_id"]].append(row)
    output = []
    conflicts = []
    duplicate_groups = 0
    duplicate_rows_removed = 0
    for nodule_id, group in grouped.items():
        labels = {row.get("binary_label") for row in group}
        if len(labels) > 1:
            conflicts.append({"nodule_id": nodule_id, "labels": sorted(labels)})
            continue
        if len(group) > 1:
            duplicate_groups += 1
            duplicate_rows_removed += len(group) - 1
        output.append(group[0])
    return output, {
        "duplicate_groups": duplicate_groups,
        "duplicate_rows_removed": duplicate_rows_removed,
        "label_conflicts": conflicts,
    }


def _sample_id(row: dict[str, str]) -> str:
    return row["nodule_id"].replace(" ", "_")


def _reader_nodule_key(row: dict[str, str]) -> str:
    return f"r{row.get('reader_index', '')}_n{row.get('raw_nodule_id', '')}"


def save_volume_outputs(
    npz_path: str | Path,
    png_path: str | Path,
    roi_volume: np.ndarray,
    metadata: dict[str, Any],
    mask: np.ndarray | None = None,
) -> None:
    if roi_volume.ndim != 4 or roi_volume.shape[0] != 1:
        raise ValueError("roi_volume must be 1,D,H,W")
    npz_out = Path(npz_path)
    png_out = Path(png_path)
    ensure_dir(npz_out.parent)
    ensure_dir(png_out.parent)
    payload: dict[str, Any] = {
        "image": roi_volume.astype(np.float32),
        "metadata": json.dumps(metadata, ensure_ascii=False),
    }
    if mask is not None:
        if mask.shape != roi_volume.shape:
            raise ValueError(f"mask shape {mask.shape} does not match image shape {roi_volume.shape}")
        payload["mask"] = mask.astype(np.uint8)
    np.savez_compressed(npz_out, **payload)
    middle = roi_volume[0, roi_volume.shape[1] // 2]
    image = Image.fromarray(np.uint8(np.clip(middle, 0.0, 1.0) * 255))
    image.save(png_out)


def preprocess_lidc_3d_rois(config_path: str | Path, limit: int | None = None) -> dict[str, Any]:
    config = load_yaml(config_path)
    paths = config.get("paths", {})
    roi_cfg = config.get("roi_volume", {})
    source_root = Path(paths.get("source_root", "LIDC-IDRI"))
    annotations_csv = Path(paths.get("annotations_csv", "data/interim/annotations/lidc_nodules.csv"))
    npz_dir = Path(paths.get("output_npz_dir", "data/processed/roi_volume_1mm_npz"))
    png_dir = Path(paths.get("output_png_dir", "data/processed/roi_volume_1mm_png"))
    metadata_dir = ensure_dir(paths.get("metadata_dir", "data/processed/metadata"))
    metadata_csv = Path(config.get("dataset", {}).get("metadata_csv", source_root / "metadata" / "metadata.csv"))
    series_map = series_path_map(metadata_csv, source_root)
    patch_shape = (
        int(roi_cfg.get("patch_depth", 64)),
        int(roi_cfg.get("patch_height", 128)),
        int(roi_cfg.get("patch_width", 128)),
    )
    window_center = float(roi_cfg.get("window_center", -600))
    window_width = float(roi_cfg.get("window_width", 1500))
    target_spacing = _target_spacing_tuple(roi_cfg.get("target_spacing_mm", [1.0, 1.0, 1.0]))
    resample_to_spacing = bool(roi_cfg.get("resample_to_spacing", True))
    require_mask = bool(roi_cfg.get("require_contour_mask", True))
    skip_incomplete_roi = bool(roi_cfg.get("skip_incomplete_roi", True))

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
            row["_source_xml_abs"] = str(source_xml)
            rows.append(row)
            if limit is not None and len(rows) >= limit:
                break
    rows, duplicate_summary = _dedupe_clean_rows(rows)
    if duplicate_summary["label_conflicts"]:
        raise ValueError(f"label conflicts in duplicate nodule_id rows: {duplicate_summary['label_conflicts'][:5]}")

    output_rows: list[dict[str, Any]] = []
    processed = 0
    skipped = 0
    rows_by_series: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        rows_by_series[row.get("_series_uid", "")].append(row)

    roi_cache: dict[Path, dict[str, list[dict[str, Any]]]] = {}
    for series_uid, series_rows in rows_by_series.items():
        series_dir = series_map.get(series_uid, Path())
        try:
            volume_hu, records = load_dicom_volume(series_dir)
            sitk_volume_hu, sitk_geometry = _load_sitk_volume(series_dir)
            if sitk_volume_hu.shape == volume_hu.shape:
                volume_hu = sitk_volume_hu
            else:
                sitk_geometry["shape_warning"] = (
                    f"SimpleITK shape {sitk_volume_hu.shape} differs from pydicom stack {volume_hu.shape}; "
                    "using pydicom HU stack for annotation alignment"
                )
            geometry = _series_geometry(records)
            original_spacing = geometry["original_spacing"]
            volume_for_crop = (
                resample_volume_to_spacing(volume_hu, original_spacing, target_spacing)
                if resample_to_spacing
                else volume_hu.astype(np.float32)
            )
            windowed = window_hu(volume_for_crop, center=window_center, width=window_width)
        except Exception as exc:
            for row in series_rows:
                skipped += 1
                output_rows.append(_skipped_row(row, npz_dir, png_dir, str(exc), patch_shape, target_spacing))
            continue

        for row in series_rows:
            warnings: list[str] = []
            status = "processed"
            coverage_status = ""
            sample_id = _sample_id(row)
            npz_path = npz_dir / f"{sample_id}.npz"
            png_path = png_dir / f"{sample_id}.png"
            try:
                source_xml = Path(row["_source_xml_abs"])
                if source_xml not in roi_cache:
                    roi_cache[source_xml] = _load_roi_points_by_nodule(source_xml)
                roi_slices = roi_cache[source_xml].get(_reader_nodule_key(row), [])
                if not roi_slices:
                    roi_slices = roi_cache[source_xml].get(row.get("raw_nodule_id", ""), [])
                if require_mask and not roi_slices:
                    raise ValueError("contour_edge_map_missing")
                original_mask = contour_mask_from_annotation(roi_slices, volume_hu.shape, records)
                mask_for_crop = (
                    resample_volume_to_spacing(original_mask, original_spacing, target_spacing, is_mask=True)
                    if resample_to_spacing
                    else original_mask.astype(np.uint8)
                )
                target_center = _original_to_target_index(
                    float(row["center_z"]),
                    float(row["center_y"]),
                    float(row["center_x"]),
                    geometry,
                    target_spacing,
                )
                crop_bounds = _crop_bounds(target_center, patch_shape)
                image_crop = _crop_with_padding(windowed, crop_bounds, patch_shape, mode="edge")
                mask_crop = _crop_with_padding(mask_for_crop, crop_bounds, patch_shape, mode="constant")
                coverage_status, mask_voxel_count, original_mask_voxel_count = _coverage_status(mask_crop, mask_for_crop)
                if coverage_status != "covered" and skip_incomplete_roi:
                    raise ValueError(coverage_status)
                metadata = {
                    "sample_id": sample_id,
                    "case_id": row["case_id"],
                    "patient_id": row["patient_id"],
                    "nodule_id": row["nodule_id"],
                    "label": int(row["binary_label"]),
                    "series_uid_present": bool(series_uid),
                    "shape": [1, *patch_shape],
                    "mask_shape": [1, *patch_shape],
                    "window_center": window_center,
                    "window_width": window_width,
                    "resample_to_spacing": resample_to_spacing,
                    "original_spacing_mm": list(original_spacing),
                    "target_spacing_mm": list(target_spacing),
                    "sitk_origin_xyz": sitk_geometry.get("origin_xyz", []),
                    "sitk_spacing_xyz": sitk_geometry.get("spacing_xyz", []),
                    "sitk_direction": sitk_geometry.get("direction", []),
                    "sitk_reader": sitk_geometry.get("reader", ""),
                    "annotation_center_zyx": [float(row["center_z"]), float(row["center_y"]), float(row["center_x"])],
                    "physical_center_mm_zyx": [
                        float(row["center_z"]),
                        float(row["center_y"]) * original_spacing[1],
                        float(row["center_x"]) * original_spacing[2],
                    ],
                    "resampled_center_index_zyx": [round(float(value), 3) for value in target_center],
                    "crop_bounds_zyx": list(crop_bounds),
                    "coverage_status": coverage_status,
                    "mask_voxel_count": mask_voxel_count,
                    "original_mask_voxel_count": original_mask_voxel_count,
                }
                save_volume_outputs(npz_path, png_path, image_crop[None, ...], metadata, mask=mask_crop[None, ...])
                processed += 1
            except Exception as exc:
                status = "skipped"
                skipped += 1
                warnings.append(str(exc))
                mask_voxel_count = 0
                original_mask_voxel_count = 0
                if not coverage_status:
                    coverage_status = "failed"
            output_rows.append(
                {
                    "sample_id": sample_id,
                    "case_id": row["case_id"],
                    "patient_id": row["patient_id"],
                    "nodule_id": row["nodule_id"],
                    "label": row.get("binary_label", ""),
                    "npz_path": safe_relative_path(npz_path),
                    "png_path": safe_relative_path(png_path),
                    "status": status,
                    "warnings": "|".join(warnings),
                    "depth": patch_shape[0],
                    "height": patch_shape[1],
                    "width": patch_shape[2],
                    "target_spacing_z_mm": target_spacing[0],
                    "target_spacing_y_mm": target_spacing[1],
                    "target_spacing_x_mm": target_spacing[2],
                    "spacing_z_mm": target_spacing[0] if resample_to_spacing else original_spacing[0],
                    "spacing_y_mm": target_spacing[1] if resample_to_spacing else original_spacing[1],
                    "spacing_x_mm": target_spacing[2] if resample_to_spacing else original_spacing[2],
                    "original_spacing_z_mm": original_spacing[0],
                    "original_spacing_y_mm": original_spacing[1],
                    "original_spacing_x_mm": original_spacing[2],
                    "slice_thickness_mm": geometry["spacing"]["slice_thickness_mm"],
                    "mask_present": status == "processed",
                    "mask_voxel_count": mask_voxel_count,
                    "original_mask_voxel_count": original_mask_voxel_count,
                    "coverage_status": coverage_status,
                }
            )

    metadata_path = metadata_dir / "lidc_roi_volume_1mm_preprocessed.csv"
    fieldnames = [
        "sample_id",
        "case_id",
        "patient_id",
        "nodule_id",
        "label",
        "npz_path",
        "png_path",
        "status",
        "warnings",
        "depth",
        "height",
        "width",
        "target_spacing_z_mm",
        "target_spacing_y_mm",
        "target_spacing_x_mm",
        "spacing_z_mm",
        "spacing_y_mm",
        "spacing_x_mm",
        "original_spacing_z_mm",
        "original_spacing_y_mm",
        "original_spacing_x_mm",
        "slice_thickness_mm",
        "mask_present",
        "mask_voxel_count",
        "original_mask_voxel_count",
        "coverage_status",
    ]
    with metadata_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(output_rows)
    return {
        "requested": len(rows),
        "processed": processed,
        "skipped": skipped,
        "metadata_csv": safe_relative_path(metadata_path),
        "patch_shape": [1, *patch_shape],
        "resample_to_spacing": resample_to_spacing,
        "target_spacing_mm": list(target_spacing),
        "duplicate_summary": duplicate_summary,
    }


def _skipped_row(
    row: dict[str, str],
    npz_dir: Path,
    png_dir: Path,
    warning: str,
    patch_shape: tuple[int, int, int],
    target_spacing: tuple[float, float, float],
) -> dict[str, Any]:
    sample_id = _sample_id(row)
    npz_path = npz_dir / f"{sample_id}.npz"
    png_path = png_dir / f"{sample_id}.png"
    return {
        "sample_id": sample_id,
        "case_id": row["case_id"],
        "patient_id": row["patient_id"],
        "nodule_id": row["nodule_id"],
        "label": row.get("binary_label", ""),
        "npz_path": safe_relative_path(npz_path),
        "png_path": safe_relative_path(png_path),
        "status": "skipped",
        "warnings": warning,
        "depth": patch_shape[0],
        "height": patch_shape[1],
        "width": patch_shape[2],
        "target_spacing_z_mm": target_spacing[0],
        "target_spacing_y_mm": target_spacing[1],
        "target_spacing_x_mm": target_spacing[2],
        "spacing_z_mm": "",
        "spacing_y_mm": "",
        "spacing_x_mm": "",
        "original_spacing_z_mm": "",
        "original_spacing_y_mm": "",
        "original_spacing_x_mm": "",
        "slice_thickness_mm": "",
        "mask_present": False,
        "mask_voxel_count": 0,
        "original_mask_voxel_count": 0,
        "coverage_status": "failed",
    }
