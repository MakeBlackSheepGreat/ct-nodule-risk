from __future__ import annotations

import json
import os
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

from src.explain.overlay import render_mask_overlay, save_overlay_image
from src.preprocess.lidc_roi import SliceRecord, crop_stack_around_roi, load_dicom_volume, window_hu
from src.preprocess.lidc_roi_3d import spacing_summary
from src.utils.paths import ensure_dir

CANDIDATE_METHOD = "lung_aware_connected_component_v1"


@dataclass(frozen=True)
class DicomCandidate:
    candidate_id: str
    center_zyx: tuple[int, int, int]
    bbox_zyx: tuple[int, int, int, int, int, int]
    confidence: float
    voxel_count: int
    roi_npz_path: Path
    preview_path: Path
    mask_preview_path: Path | None = None
    mask_path: Path | None = None
    center_slice_file: dict[str, Any] | None = None
    candidate_slice_files: list[dict[str, Any]] = field(default_factory=list)
    neighbor_slice_files: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        z0, z1, y0, y1, x0, x1 = self.bbox_zyx
        z, y, x = self.center_zyx
        display_index = None
        if self.center_slice_file:
            display_index = self.center_slice_file.get("display_index")
        slice_label = f"第 {int(display_index)} 层" if display_index is not None else f"第 {z + 1} 层"
        candidate_label = f"{slice_label} · x{x} y{y}"
        return {
            "candidate_id": self.candidate_id,
            "candidate_label": candidate_label,
            "center_zyx": [z, y, x],
            "center_xyz": [x, y, z],
            "bbox_zyx": [z0, z1, y0, y1, x0, x1],
            "confidence": self.confidence,
            "voxel_count": self.voxel_count,
            "roi_path": str(self.roi_npz_path),
            "preview_path": str(self.preview_path),
            "mask_preview_path": str(self.mask_preview_path) if self.mask_preview_path else None,
            "mask_path": str(self.mask_path) if self.mask_path else None,
            "center_slice_file": self.center_slice_file,
            "candidate_slice_files": self.candidate_slice_files,
            "neighbor_slice_files": self.neighbor_slice_files,
            "candidate_source": CANDIDATE_METHOD,
        }


def normalize_uploaded_dicom_files(files: list[str | Path], output_dir: str | Path) -> Path:
    out_dir = ensure_dir(output_dir)
    for index, source in enumerate(files):
        path = Path(source)
        if not path.exists() or path.is_dir():
            continue
        target = out_dir / f"{index:05d}_{path.name}"
        if target.exists():
            continue
        try:
            os.link(path, target)
        except OSError:
            shutil.copy2(path, target)
    return out_dir


def _slice_file_reference(
    records: list[SliceRecord],
    index: int,
    *,
    role: str,
    center_z: int,
) -> dict[str, Any] | None:
    if not records:
        return None
    safe_index = max(0, min(int(index), len(records) - 1))
    record = records[safe_index]
    return {
        "role": role,
        "z_index": safe_index,
        "display_index": safe_index + 1,
        "offset_from_center": safe_index - int(center_z),
        "dicom_filename": record.path.name,
        "dicom_path": str(record.path),
        "instance_number": int(record.instance_number),
        "sop_instance_uid": record.sop_instance_uid,
        "z_position": float(record.z_position),
    }


def _candidate_slice_file_references(
    records: list[SliceRecord],
    center_zyx: tuple[int, int, int],
    bbox_zyx: tuple[int, int, int, int, int, int],
    *,
    neighbor_radius: int = 2,
) -> dict[str, Any]:
    center_z = max(0, min(int(center_zyx[0]), max(0, len(records) - 1)))
    z0, z1, *_ = bbox_zyx
    start = max(0, min(int(z0), len(records)))
    stop = max(start + 1, min(int(z1), len(records)))
    candidate_indices = list(range(start, stop)) if records else []
    if records and center_z not in candidate_indices:
        candidate_indices.append(center_z)
        candidate_indices.sort()

    neighbor_candidates = [
        *range(start - neighbor_radius, start),
        *range(stop, stop + neighbor_radius),
    ]
    neighbor_indices = sorted(
        {
            index
            for index in neighbor_candidates
            if 0 <= index < len(records) and index not in set(candidate_indices)
        }
    )

    return {
        "center_slice_file": _slice_file_reference(records, center_z, role="center", center_z=center_z),
        "candidate_slice_files": [
            item
            for item in (
                _slice_file_reference(records, index, role="candidate", center_z=center_z)
                for index in candidate_indices
            )
            if item is not None
        ],
        "neighbor_slice_files": [
            item
            for item in (
                _slice_file_reference(records, index, role="neighbor", center_z=center_z)
                for index in neighbor_indices
            )
            if item is not None
        ],
    }


def _largest_components(
    mask: np.ndarray,
    max_candidates: int,
    *,
    spacing: dict[str, float | None] | None = None,
) -> list[dict[str, Any]]:
    try:
        import scipy.ndimage as ndi
    except Exception as exc:  # pragma: no cover
        raise RuntimeError("scipy is required for DICOM candidate extraction") from exc

    spacing = spacing or {}
    z_mm = float(spacing.get("spacing_z_mm") or spacing.get("slice_thickness_mm") or 1.0)
    y_mm = float(spacing.get("spacing_y_mm") or 1.0)
    x_mm = float(spacing.get("spacing_x_mm") or 1.0)
    voxel_volume = max(1e-6, z_mm * y_mm * x_mm)
    min_voxels = max(3, int(round(3.0 / voxel_volume)))
    max_voxels = max(min_voxels + 1, int(round(15000.0 / voxel_volume)))

    labels, count = ndi.label(mask)
    components: list[dict[str, Any]] = []
    for label in range(1, int(count) + 1):
        coords = np.argwhere(labels == label)
        voxel_count = int(coords.shape[0])
        if voxel_count < min_voxels or voxel_count > max_voxels:
            continue
        z0, y0, x0 = coords.min(axis=0)
        z1, y1, x1 = coords.max(axis=0) + 1
        depth_mm = max(1.0, float(z1 - z0) * z_mm)
        height_mm = max(1.0, float(y1 - y0) * y_mm)
        width_mm = max(1.0, float(x1 - x0) * x_mm)
        max_dim = max(depth_mm, height_mm, width_mm)
        min_dim = min(depth_mm, height_mm, width_mm)
        if max_dim > 45.0 or min_dim < 1.0:
            continue
        cz, cy, cx = coords.mean(axis=0)
        compactness = float(min_dim / max_dim) if max_dim > 0 else 0.0
        score = float(voxel_count) * max(0.1, compactness)
        components.append(
            {
                "center": (int(round(cz)), int(round(cy)), int(round(cx))),
                "bbox": (int(z0), int(z1), int(y0), int(y1), int(x0), int(x1)),
                "voxel_count": voxel_count,
                "score": score,
            }
        )
    components.sort(key=lambda item: item["score"], reverse=True)
    return components[:max_candidates]


def _lung_mask(volume_hu: np.ndarray) -> np.ndarray:
    try:
        import scipy.ndimage as ndi
    except Exception as exc:  # pragma: no cover
        raise RuntimeError("scipy is required for DICOM lung extraction") from exc

    # Keep intrathoracic low-density lung-like voxels while excluding typical
    # outside-air background near -1000 HU. This is still heuristic, but it is
    # materially safer than selecting all soft tissue in the whole body.
    lung_air = (volume_hu > -990.0) & (volume_hu < -320.0)
    structure = np.ones((3, 3), dtype=bool)
    masks = np.zeros_like(lung_air, dtype=bool)
    for z_index in range(lung_air.shape[0]):
        slice_mask = lung_air[z_index]
        lung = slice_mask
        lung = ndi.binary_opening(lung, structure=structure)
        lung = ndi.binary_closing(lung, structure=np.ones((5, 5), dtype=bool))
        lung = ndi.binary_fill_holes(lung)
        labels, count = ndi.label(lung)
        if count:
            sizes = ndi.sum(lung, labels, index=np.arange(1, count + 1))
            order = np.argsort(sizes)
            keep = [int(label) for label in (order[-2:] + 1) if sizes[label - 1] >= 32]
            lung = np.isin(labels, keep)
        masks[z_index] = lung
    masks = ndi.binary_closing(masks, structure=np.ones((3, 5, 5), dtype=bool))
    return masks


def _candidate_mask(volume_hu: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    try:
        import scipy.ndimage as ndi
    except Exception as exc:  # pragma: no cover
        raise RuntimeError("scipy is required for DICOM candidate extraction") from exc

    lung = _lung_mask(volume_hu)
    soft_tissue_inside_lung = (volume_hu > -350.0) & (volume_hu < 250.0) & lung
    soft_tissue_inside_lung = ndi.binary_opening(
        soft_tissue_inside_lung,
        structure=np.ones((1, 2, 2), dtype=bool),
    )
    soft_tissue_inside_lung = ndi.binary_closing(
        soft_tissue_inside_lung,
        structure=np.ones((2, 3, 3), dtype=bool),
    )
    if int(soft_tissue_inside_lung.sum()) < 16:
        fallback = (volume_hu > -850.0) & (volume_hu < -150.0) & lung
        return fallback, lung
    return soft_tissue_inside_lung, lung


def _fallback_component(volume_hu: np.ndarray) -> dict[str, Any]:
    z, y, x = (int(value // 2) for value in volume_hu.shape)
    z0, z1 = max(0, z - 2), min(volume_hu.shape[0], z + 3)
    y0, y1 = max(0, y - 24), min(volume_hu.shape[1], y + 24)
    x0, x1 = max(0, x - 24), min(volume_hu.shape[2], x + 24)
    return {"center": (z, y, x), "bbox": (z0, z1, y0, y1, x0, x1), "voxel_count": 0}


def _save_candidate_preview(
    preview_path: Path,
    windowed: np.ndarray,
    center_zyx: tuple[int, int, int],
    bbox_zyx: tuple[int, int, int, int, int, int],
    mask: np.ndarray | None = None,
) -> None:
    ensure_dir(preview_path.parent)
    z, y, x = center_zyx
    z = max(0, min(z, windowed.shape[0] - 1))

    def slice_image(slice_index: int) -> Image.Image:
        slice_index = max(0, min(slice_index, windowed.shape[0] - 1))
        return Image.fromarray(np.uint8(np.clip(windowed[slice_index], 0.0, 1.0) * 255)).convert("RGB")

    def draw_marker(image: Image.Image) -> None:
        draw = ImageDraw.Draw(image)
        sx = image.width / float(windowed.shape[2])
        sy = image.height / float(windowed.shape[1])
        cx = int(round(x * sx))
        cy = int(round(y * sy))
        box_half = int(round(min(image.width, image.height) * 0.075))
        x0 = max(0, cx - box_half)
        y0 = max(0, cy - box_half)
        x1 = min(image.width - 1, cx + box_half)
        y1 = min(image.height - 1, cy + box_half)
        draw.rectangle((x0, y0, x1, y1), outline=(248, 113, 113), width=3)
        draw.line((cx - 12, cy, cx + 12, cy), fill=(20, 184, 166), width=3)
        draw.line((cx, cy - 12, cx, cy + 12), fill=(20, 184, 166), width=3)

    def draw_bbox(image: Image.Image) -> None:
        draw = ImageDraw.Draw(image)
        z0, z1, y0, y1, x0, x1 = bbox_zyx
        if not (z0 <= z < z1):
            return
        sx = image.width / float(windowed.shape[2])
        sy = image.height / float(windowed.shape[1])
        rect = (
            int(round(x0 * sx)),
            int(round(y0 * sy)),
            int(round(x1 * sx)),
            int(round(y1 * sy)),
        )
        draw.rectangle(rect, outline=(37, 99, 235), width=3)

    full = slice_image(z).resize((768, 768), Image.Resampling.BILINEAR)
    draw_marker(full)
    draw_bbox(full)
    preview_path.parent.mkdir(parents=True, exist_ok=True)
    full.save(preview_path)


def _save_mask_preview(
    preview_path: Path,
    windowed: np.ndarray,
    mask: np.ndarray,
    center_zyx: tuple[int, int, int],
) -> None:
    z = max(0, min(int(center_zyx[0]), windowed.shape[0] - 1))
    overlay = render_mask_overlay(windowed[z], mask[z], color=(37, 99, 235), alpha=0.46)
    save_overlay_image(preview_path, overlay)


def prepare_dicom_series_candidates(
    series_dir: str | Path,
    output_dir: str | Path = "artifacts/dicom_runtime",
    *,
    max_candidates: int = 3,
    image_size: int = 224,
    channels: int = 5,
    window_center: float = -600.0,
    window_width: float = 1500.0,
) -> dict[str, Any]:
    source_dir = Path(series_dir)
    volume_hu, records = load_dicom_volume(source_dir)
    if volume_hu.ndim != 3:
        raise ValueError("DICOM volume must be z,y,x")
    out_dir = ensure_dir(Path(output_dir) / source_dir.name)
    roi_dir = ensure_dir(out_dir / "roi_npz")
    preview_dir = ensure_dir(out_dir / "preview")

    spacing = spacing_summary(records)
    windowed = window_hu(volume_hu, center=window_center, width=window_width)
    candidate_mask, lung_mask = _candidate_mask(volume_hu)
    components = _largest_components(candidate_mask, max_candidates=max_candidates, spacing=spacing)
    fallback_used = False
    if not components:
        components = [_fallback_component(volume_hu)]
        fallback_used = True

    candidates: list[DicomCandidate] = []
    for index, component in enumerate(components, start=1):
        center_zyx = component["center"]
        bbox_zyx = component["bbox"]
        component_mask = np.zeros(candidate_mask.shape, dtype=np.uint8)
        if component.get("voxel_count", 0) > 0:
            z0, z1, y0, y1, x0, x1 = bbox_zyx
            local = candidate_mask[z0:z1, y0:y1, x0:x1].astype(np.uint8)
            component_mask[z0:z1, y0:y1, x0:x1] = local
        roi_stack = crop_stack_around_roi(
            windowed,
            center_x=float(center_zyx[2]),
            center_y=float(center_zyx[1]),
            center_z_index=int(center_zyx[0]),
            image_size=image_size,
            channels=channels,
        )
        candidate_id = f"dicom_candidate_{index:02d}"
        roi_path = roi_dir / f"{candidate_id}.npz"
        preview_path = preview_dir / f"{candidate_id}.png"
        mask_preview_path = preview_dir / f"{candidate_id}_mask.png"
        mask_path = roi_dir / f"{candidate_id}_candidate_mask.npz"
        slice_files = _candidate_slice_file_references(records, center_zyx, bbox_zyx)
        metadata = {
            "input_type": "dicom_series_candidate_roi",
            "candidate_id": candidate_id,
            "center_zyx": list(center_zyx),
            "bbox_zyx": list(bbox_zyx),
            "center_slice_file": slice_files["center_slice_file"],
            "candidate_slice_files": slice_files["candidate_slice_files"],
            "neighbor_slice_files": slice_files["neighbor_slice_files"],
            "window_center": window_center,
            "window_width": window_width,
            "source_series_dir": str(source_dir),
            "detector": CANDIDATE_METHOD,
            "candidate_mask_type": "lung_aware_heuristic_not_trained_segmentation",
        }
        np.savez_compressed(roi_path, image=roi_stack.astype(np.float32), metadata=json.dumps(metadata, ensure_ascii=False))
        np.savez_compressed(
            mask_path,
            mask=component_mask.astype(np.uint8),
            lung_mask=lung_mask.astype(np.uint8),
            metadata=json.dumps(metadata, ensure_ascii=False),
        )
        _save_candidate_preview(preview_path, windowed, center_zyx, bbox_zyx, component_mask)
        _save_mask_preview(mask_preview_path, windowed, component_mask, center_zyx)
        confidence = min(0.95, 0.25 + np.log1p(float(component["voxel_count"])) / 12.0)
        if fallback_used:
            confidence = 0.1
        candidates.append(
            DicomCandidate(
                candidate_id=candidate_id,
                center_zyx=center_zyx,
                bbox_zyx=bbox_zyx,
                confidence=float(confidence),
                voxel_count=int(component["voxel_count"]),
                roi_npz_path=roi_path,
                preview_path=preview_path,
                mask_preview_path=mask_preview_path,
                mask_path=mask_path,
                center_slice_file=slice_files["center_slice_file"],
                candidate_slice_files=slice_files["candidate_slice_files"],
                neighbor_slice_files=slice_files["neighbor_slice_files"],
            )
        )

    return {
        "input_type": "dicom_series",
        "series_dir": str(source_dir),
        "slice_count": int(volume_hu.shape[0]),
        "shape_zyx": [int(value) for value in volume_hu.shape],
        "spacing": spacing,
        "window_center": window_center,
        "window_width": window_width,
        "candidate_method": CANDIDATE_METHOD,
        "candidate_mask_type": "lung_aware_heuristic_not_trained_segmentation",
        "fallback_used": fallback_used,
        "candidates": [candidate.to_dict() for candidate in candidates],
        "primary_preview_path": str(candidates[0].preview_path) if candidates else None,
        "output_dir": str(out_dir),
    }
