from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal

from src.utils.warnings import DISCLAIMER_TEXT, STATUS_COMPLETED

InputType = Literal["roi_image", "roi_npz", "roi_package", "candidate_package", "dicom_series", "nifti_volume"]


@dataclass
class ImagingCase:
    case_id: str
    patient_id: str | None = None
    source_dataset: str | None = None
    input_type: InputType = "roi_image"
    series_id: str | None = None
    permitted_use: str = "transient_upload"
    quality_status: str = "accepted"
    quality_warnings: list[dict[str, Any]] = field(default_factory=list)
    metadata_summary: dict[str, Any] = field(default_factory=dict)


@dataclass
class NoduleFinding:
    nodule_id: str
    case_id: str
    candidate_source: str = "uploaded_roi"
    center_xyz: list[float] | None = None
    roi_path: str | None = None
    candidate_mask_path: str | None = None
    diameter_mm: float | None = None
    volume_mm3: float | None = None
    label_source: str | None = None
    binary_label: int | None = None
    risk_label_3class: str | None = None
    uncertainty_status: str = "label_missing"
    candidate_quality: str = "accepted"


@dataclass
class ModelConfig:
    config_path: str
    config_role: str = "demo_runtime"
    model_version: str = "fixture-baseline-v0"
    model_members: list[dict[str, Any]] = field(default_factory=list)
    threshold_strategy: str = "fixed"
    risk_mapping: dict[str, Any] = field(default_factory=dict)
    device_policy: str = "auto"
    explainability_enabled: bool = True
    quantification_enabled: bool = True
    created_from_run: str | None = None


@dataclass
class PredictionResult:
    status: str = STATUS_COMPLETED
    case_id: str | None = None
    nodule_id: str | None = None
    input_filename: str | None = None
    model_version: str = "fixture-baseline-v0"
    preprocessing_summary: dict[str, Any] = field(default_factory=dict)
    risk_probability: float | None = None
    risk_category: str = "unavailable"
    confidence: float | None = None
    threshold: float | None = None
    lesion_evidence: dict[str, Any] = field(default_factory=dict)
    explanation_evidence: dict[str, Any] = field(default_factory=dict)
    quantification: dict[str, Any] = field(default_factory=dict)
    warnings: list[dict[str, Any]] = field(default_factory=list)
    timing_ms: dict[str, float] = field(default_factory=dict)
    resource_summary: dict[str, Any] = field(default_factory=dict)
    disclaimer_shown: bool = True
    report_path: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class BenchmarkManifest:
    manifest_id: str
    manifest_path: str
    dataset_name: str
    split_name: str
    items: list[dict[str, Any]] = field(default_factory=list)
    label_availability: str = "none"
    leakage_checked: bool = False
    leakage_detected: bool = False
    inclusion_notes: str = ""


@dataclass
class BenchmarkReport:
    run_id: str
    config_path: str
    manifest_path: str
    model_version: str
    prediction_csv: str
    metrics: dict[str, Any] = field(default_factory=dict)
    failure_summary: dict[str, Any] = field(default_factory=dict)
    artifact_manifest: list[str] = field(default_factory=list)
    repeatability_tolerance: dict[str, Any] = field(
        default_factory=lambda: {"cpu_abs": 1e-6, "gpu_abs_max": 1e-4}
    )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class DemoCasePackage:
    package_id: str
    case_list: list[dict[str, Any]]
    preview_assets: list[str] = field(default_factory=list)
    expected_status: str = "completed"
    expected_fields: list[str] = field(default_factory=list)
    allowed_for_release: bool = False
    disclaimer_text: str = DISCLAIMER_TEXT


def path_to_case_id(path: str | Path) -> str:
    return Path(path).stem.replace(" ", "_")
