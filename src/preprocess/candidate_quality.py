from __future__ import annotations

from typing import Any


def candidate_quality_errors(manifest: dict[str, Any]) -> list[str]:
    errors: list[str] = []
    candidates = manifest.get("candidates", [])
    if not isinstance(candidates, list) or not candidates:
        errors.append("candidate_list_missing")
        return errors
    for candidate in candidates:
        if float(candidate.get("confidence", 0.0) or 0.0) < 0.5:
            errors.append("candidate_confidence_low")
        if not candidate.get("roi_path") and not candidate.get("mask_path"):
            errors.append("candidate_roi_or_mask_missing")
        center = candidate.get("center_xyz")
        if center is not None and (not isinstance(center, list) or len(center) != 3):
            errors.append("candidate_geometry_invalid")
    if manifest.get("candidate_quality") == "blocked":
        errors.append("candidate_quality_blocked")
    return sorted(set(errors))
