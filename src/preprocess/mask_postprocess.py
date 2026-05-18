from __future__ import annotations

from collections import deque
from typing import Any

import numpy as np


def _as_2d(mask: np.ndarray) -> np.ndarray:
    arr = np.asarray(mask, dtype=np.float32)
    if arr.ndim == 3 and arr.shape[0] == 1:
        arr = arr[0]
    if arr.ndim != 2:
        raise ValueError(f"mask must be 2D or 1,H,W, got {arr.shape}")
    return arr


def _label_components(binary: np.ndarray) -> tuple[np.ndarray, int]:
    try:
        import scipy.ndimage as ndi

        labels, count = ndi.label(binary.astype(bool))
        return labels.astype(np.int32), int(count)
    except Exception:
        labels = np.zeros(binary.shape, dtype=np.int32)
        count = 0
        height, width = binary.shape
        for y in range(height):
            for x in range(width):
                if not binary[y, x] or labels[y, x]:
                    continue
                count += 1
                queue: deque[tuple[int, int]] = deque([(y, x)])
                labels[y, x] = count
                while queue:
                    cy, cx = queue.popleft()
                    for ny in (cy - 1, cy, cy + 1):
                        for nx in (cx - 1, cx, cx + 1):
                            if ny == cy and nx == cx:
                                continue
                            if 0 <= ny < height and 0 <= nx < width and binary[ny, nx] and not labels[ny, nx]:
                                labels[ny, nx] = count
                                queue.append((ny, nx))
        return labels, count


def largest_connected_component(mask: np.ndarray) -> np.ndarray:
    binary = _as_2d(mask) > 0
    if int(binary.sum()) == 0:
        return binary.astype(np.float32)
    labels, count = _label_components(binary)
    if count <= 1:
        return binary.astype(np.float32)
    sizes = np.bincount(labels.reshape(-1), minlength=count + 1)
    sizes[0] = 0
    keep = int(np.argmax(sizes))
    return (labels == keep).astype(np.float32)


def mask_quality_features(
    mask: np.ndarray,
    *,
    min_area_px: int = 32,
    max_area_px: int = 1800,
    min_lcc_ratio: float = 0.90,
) -> dict[str, Any]:
    binary = _as_2d(mask) > 0
    area = int(binary.sum())
    labels, count = _label_components(binary)
    sizes = np.bincount(labels.reshape(-1), minlength=count + 1) if count else np.asarray([0])
    largest_area = int(sizes[1:].max()) if count else 0
    lcc_ratio = float(largest_area / area) if area > 0 else 0.0
    too_small = area < int(min_area_px)
    too_large = area > int(max_area_px)
    fragmented = area > 0 and lcc_ratio < float(min_lcc_ratio)
    valid = area > 0 and not too_small and not too_large and not fragmented
    return {
        "area_px": area,
        "component_count": int(count),
        "largest_component_area_px": largest_area,
        "largest_component_ratio": lcc_ratio,
        "empty": area == 0,
        "too_small": too_small,
        "too_large": too_large,
        "fragmented": fragmented,
        "valid": valid,
        "min_area_px": int(min_area_px),
        "max_area_px": int(max_area_px),
        "min_lcc_ratio": float(min_lcc_ratio),
    }


def postprocess_mask_channel(mask: np.ndarray, config: dict[str, Any] | None = None) -> tuple[np.ndarray, dict[str, Any]]:
    cfg = config or {}
    threshold = float(cfg.get("threshold", 0.5))
    min_area_px = int(cfg.get("min_area_px", 32))
    max_area_px = int(cfg.get("max_area_px", 1800))
    min_lcc_ratio = float(cfg.get("min_lcc_ratio", 0.90))
    invalid_policy = str(cfg.get("invalid_policy", "keep"))
    largest_component_only = bool(cfg.get("largest_component_only", False))

    binary = (_as_2d(mask) >= threshold).astype(np.float32)
    before = mask_quality_features(
        binary,
        min_area_px=min_area_px,
        max_area_px=max_area_px,
        min_lcc_ratio=min_lcc_ratio,
    )
    processed = binary
    action = "kept"
    if largest_component_only:
        processed = largest_connected_component(processed)
        action = "largest_component"
    if not before["valid"]:
        if invalid_policy == "zero_invalid_mask":
            processed = np.zeros_like(binary, dtype=np.float32)
            action = "zero_invalid_mask"
        elif invalid_policy == "largest_component_invalid_mask":
            processed = largest_connected_component(binary)
            action = "largest_component_invalid_mask"
        elif invalid_policy not in {"keep", "none", ""}:
            raise ValueError(f"Unsupported mask invalid_policy: {invalid_policy}")

    after = mask_quality_features(
        processed,
        min_area_px=min_area_px,
        max_area_px=max_area_px,
        min_lcc_ratio=min_lcc_ratio,
    )
    return processed.astype(np.float32), {
        "enabled": bool(cfg.get("enabled", True)),
        "threshold": threshold,
        "invalid_policy": invalid_policy,
        "largest_component_only": largest_component_only,
        "action": action,
        "before": before,
        "after": after,
    }
