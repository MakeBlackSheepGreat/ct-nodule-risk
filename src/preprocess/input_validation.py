from __future__ import annotations

import json
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from PIL import Image

from src.preprocess.candidate_package import validate_candidate_manifest
from src.utils.warnings import STATUS_INVALID_INPUT, warning

SUPPORTED_IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".tif", ".tiff"}


@dataclass
class ValidationResult:
    accepted: bool
    input_type: str
    path: Path
    status: str = "accepted"
    metadata: dict[str, Any] = field(default_factory=dict)
    warnings: list[dict[str, Any]] = field(default_factory=list)
    reason: str | None = None


def detect_input_type(path: str | Path) -> str:
    p = Path(path)
    if p.is_dir():
        if (p / "manifest.json").exists() or (p / "metadata.json").exists():
            return "candidate_package"
        if any(child.suffix.lower() == ".dcm" for child in p.rglob("*")):
            return "dicom_series"
    suffix = p.suffix.lower()
    if suffix in SUPPORTED_IMAGE_EXTENSIONS:
        return "roi_image"
    if suffix == ".npz":
        return "roi_npz"
    if suffix == ".zip":
        return "candidate_package"
    if suffix in {".nii", ".gz", ".mhd", ".raw"}:
        return "nifti_volume" if suffix in {".nii", ".gz"} else "volume_file"
    if suffix == ".dcm":
        return "dicom_series"
    return "unknown"


def validate_roi_image(path: str | Path, min_short_side: int = 32, max_long_side: int = 1024) -> ValidationResult:
    p = Path(path)
    if p.suffix.lower() not in SUPPORTED_IMAGE_EXTENSIONS:
        return ValidationResult(False, "unknown", p, STATUS_INVALID_INPUT, reason="unsupported image format", warnings=[warning("unsupported_format")])
    try:
        with Image.open(p) as img:
            width, height = img.size
            if min(width, height) < min_short_side or max(width, height) > max_long_side:
                return ValidationResult(False, "roi_image", p, "quality_blocked", reason="image size out of bounds", warnings=[warning("quality_blocked")])
            mode = img.mode
    except Exception as exc:
        return ValidationResult(False, "roi_image", p, STATUS_INVALID_INPUT, reason=str(exc), warnings=[warning("unsupported_format", str(exc), True)])
    return ValidationResult(
        True,
        "roi_image",
        p,
        metadata={"width": width, "height": height, "mode": mode, "ct_metadata": "missing"},
        warnings=[warning("metadata_missing")],
    )


def _load_package_manifest(path: Path) -> dict[str, Any]:
    if path.is_dir():
        for name in ("manifest.json", "metadata.json"):
            candidate = path / name
            if candidate.exists():
                return json.loads(candidate.read_text(encoding="utf-8"))
    if path.suffix.lower() == ".zip":
        with zipfile.ZipFile(path) as zf:
            for name in ("manifest.json", "metadata.json"):
                if name in zf.namelist():
                    return json.loads(zf.read(name).decode("utf-8"))
    return {}


def validate_candidate_package(path: str | Path) -> ValidationResult:
    p = Path(path)
    manifest = _load_package_manifest(p)
    required = {"case_id", "input_type", "permitted_use"}
    missing = sorted(required - set(manifest))
    if missing:
        return ValidationResult(
            False,
            "candidate_package",
            p,
            STATUS_INVALID_INPUT,
            metadata=manifest,
            reason=f"missing package fields: {missing}",
            warnings=[warning("unsupported_format", f"missing package fields: {missing}", True)],
        )
    package_type = str(manifest.get("input_type") or "candidate_package")
    package_errors = validate_candidate_manifest(manifest)
    if package_errors:
        return ValidationResult(
            False,
            package_type,
            p,
            "quality_blocked",
            metadata=manifest,
            reason=";".join(package_errors),
            warnings=[warning("quality_blocked", "; ".join(package_errors), True)],
        )
    return ValidationResult(True, package_type, p, metadata=manifest)


def validate_input(path: str | Path) -> ValidationResult:
    p = Path(path)
    input_type = detect_input_type(p)
    if input_type == "roi_image":
        return validate_roi_image(p)
    if input_type in {"candidate_package", "roi_npz"}:
        return validate_candidate_package(p) if input_type == "candidate_package" else ValidationResult(True, "roi_npz", p)
    if input_type in {"dicom_series", "nifti_volume", "volume_file"}:
        return ValidationResult(False, input_type, p, "quality_blocked", reason="full CT requires candidate localization", warnings=[warning("not_roi_input")])
    return ValidationResult(False, "unknown", p, STATUS_INVALID_INPUT, reason="unsupported input", warnings=[warning("unsupported_format")])
