from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image


def lesion_marker(input_path: str | Path) -> dict[str, str]:
    return {"type": "roi_marker", "source": Path(input_path).name, "note": "ROI-level lesion evidence"}


def heatmap_placeholder(input_path: str | Path) -> dict[str, str]:
    return {"type": "attention_placeholder", "source": Path(input_path).name, "note": "Heatmap requires trained model hooks"}


def candidate_overlay(candidate: dict[str, object]) -> dict[str, object]:
    return {"type": "candidate_overlay", "candidate": candidate, "note": "Candidate-level localization evidence"}


def normalize_uint8(image: np.ndarray) -> np.ndarray:
    array = np.asarray(image, dtype=np.float32)
    if array.size == 0:
        return np.zeros((1, 1), dtype=np.uint8)
    if float(array.max()) <= 1.0:
        array = array * 255.0
    return np.clip(array, 0, 255).astype(np.uint8)


def ensure_rgb(image: np.ndarray) -> np.ndarray:
    array = normalize_uint8(image)
    if array.ndim == 2:
        return np.stack([array, array, array], axis=-1)
    if array.ndim == 3 and array.shape[-1] == 1:
        return np.repeat(array, 3, axis=-1)
    if array.ndim == 3 and array.shape[-1] >= 3:
        return array[..., :3]
    raise ValueError(f"unsupported image shape for overlay: {array.shape}")


def _resize_2d(array: np.ndarray, shape_hw: tuple[int, int]) -> np.ndarray:
    if array.shape[:2] == shape_hw:
        return array.astype(np.float32)
    image = Image.fromarray(normalize_uint8(array))
    return np.asarray(image.resize((shape_hw[1], shape_hw[0]), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0


def render_mask_overlay(
    image: np.ndarray,
    mask: np.ndarray,
    *,
    color: tuple[int, int, int] = (37, 99, 235),
    alpha: float = 0.42,
) -> np.ndarray:
    base = ensure_rgb(image).astype(np.float32)
    resized_mask = _resize_2d(np.asarray(mask, dtype=np.float32), base.shape[:2])
    binary_mask = resized_mask > 0.5
    overlay = base.copy()
    if np.any(binary_mask):
        overlay[binary_mask] = (1.0 - alpha) * overlay[binary_mask] + alpha * np.asarray(color, dtype=np.float32)
    return np.clip(overlay, 0, 255).astype(np.uint8)


def render_heatmap_overlay(image: np.ndarray, heatmap: np.ndarray, *, alpha: float = 0.42) -> np.ndarray:
    base = ensure_rgb(image).astype(np.float32)
    heat = _resize_2d(np.asarray(heatmap, dtype=np.float32), base.shape[:2])
    heat = heat - float(heat.min())
    denom = float(heat.max()) if float(heat.max()) > 0 else 1.0
    heat = heat / denom
    try:
        import cv2

        color_map = cv2.applyColorMap((heat * 255).astype(np.uint8), cv2.COLORMAP_JET)
        color_map = cv2.cvtColor(color_map, cv2.COLOR_BGR2RGB).astype(np.float32)
    except Exception:
        color_map = np.stack(
            [
                np.clip(1.5 * heat, 0.0, 1.0) * 255,
                np.clip(1.5 * (1.0 - np.abs(heat - 0.5) * 2), 0.0, 1.0) * 255,
                np.clip(1.5 * (1.0 - heat), 0.0, 1.0) * 255,
            ],
            axis=-1,
        ).astype(np.float32)
    return np.clip((1.0 - alpha) * base + alpha * color_map, 0, 255).astype(np.uint8)


def save_overlay_image(path: str | Path, image: np.ndarray) -> str:
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(ensure_rgb(image)).save(output_path)
    return str(output_path)
