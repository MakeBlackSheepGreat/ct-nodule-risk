from __future__ import annotations

from typing import Any

from src.utils.warnings import warning


def metadata_warnings(metadata: dict[str, Any]) -> list[dict[str, Any]]:
    warnings = []
    if not metadata.get("spacing_mm") and metadata.get("ct_metadata") == "missing":
        warnings.append(warning("metadata_missing"))
    if metadata.get("roi_out_of_bounds"):
        warnings.append(warning("quality_blocked", "ROI is out of image bounds", True))
    return warnings


def window_hu(array, center: float = -600, width: float = 1500):
    low = center - width / 2
    high = center + width / 2
    try:
        import numpy as np

        return np.clip(array, low, high)
    except Exception:
        return array
