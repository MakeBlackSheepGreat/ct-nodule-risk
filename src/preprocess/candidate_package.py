from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from src.preprocess.candidate_quality import candidate_quality_errors

REQUIRED_PACKAGE_FIELDS = {"case_id", "input_type", "permitted_use"}


def load_candidate_manifest(path: str | Path) -> dict[str, Any]:
    p = Path(path)
    manifest_path = p / "manifest.json" if p.is_dir() else p
    return json.loads(manifest_path.read_text(encoding="utf-8"))


def validate_candidate_manifest(manifest: dict[str, Any]) -> list[str]:
    errors = [f"missing_{field}" for field in sorted(REQUIRED_PACKAGE_FIELDS - set(manifest))]
    if manifest.get("input_type") == "candidate_package":
        errors.extend(candidate_quality_errors(manifest))
    return errors


def primary_candidate_roi(package_path: str | Path, manifest: dict[str, Any]) -> Path | None:
    candidates = manifest.get("candidates", [])
    if not candidates:
        return None
    roi_path = candidates[0].get("roi_path")
    if not roi_path:
        return None
    path = Path(roi_path)
    return path if path.is_absolute() else Path(package_path) / path
