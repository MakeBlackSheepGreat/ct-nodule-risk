from __future__ import annotations

from pathlib import Path
from typing import Any

from src.preprocess.candidate_package import primary_candidate_roi


def classifier_input_from_package(package_path: str | Path, metadata: dict[str, Any]) -> Path:
    if metadata.get("input_type") == "candidate_package":
        roi = primary_candidate_roi(package_path, metadata)
        if roi and roi.exists():
            return roi
    roi_path = metadata.get("roi_path")
    if roi_path:
        path = Path(roi_path)
        candidate = path if path.is_absolute() else Path(package_path) / path
        if candidate.exists():
            return candidate
    return Path(package_path)


def candidate_evidence(package_path: str | Path, metadata: dict[str, Any]) -> dict[str, Any]:
    candidates = metadata.get("candidates", [])
    return {
        "type": "candidate_package",
        "source": Path(package_path).name,
        "candidate_count": len(candidates) if isinstance(candidates, list) else 0,
        "primary_candidate": candidates[0] if isinstance(candidates, list) and candidates else {},
    }
