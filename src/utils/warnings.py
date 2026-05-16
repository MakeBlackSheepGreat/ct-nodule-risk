from __future__ import annotations

from dataclasses import dataclass

DISCLAIMER_TEXT = (
    "Research prototype only. This result is not a clinical diagnosis and must not "
    "replace physician review."
)

STATUS_COMPLETED = "completed"
STATUS_INVALID_INPUT = "invalid_input"
STATUS_QUALITY_BLOCKED = "quality_blocked"
STATUS_CLASSIFICATION_UNAVAILABLE = "classification_unavailable"
STATUS_FAILED = "failed"

TERMINAL_STATUSES = {
    STATUS_COMPLETED,
    STATUS_INVALID_INPUT,
    STATUS_QUALITY_BLOCKED,
    STATUS_CLASSIFICATION_UNAVAILABLE,
    STATUS_FAILED,
}


@dataclass(frozen=True)
class WarningMessage:
    code: str
    message: str
    blocking: bool = False

    def to_dict(self) -> dict[str, object]:
        return {"code": self.code, "message": self.message, "blocking": self.blocking}


WARNING_CATALOG: dict[str, WarningMessage] = {
    "metadata_missing": WarningMessage(
        "metadata_missing",
        "CT spacing/window metadata is missing; quantitative diameter/volume claims are disabled.",
    ),
    "unsupported_format": WarningMessage(
        "unsupported_format", "Input format is not supported.", blocking=True
    ),
    "not_roi_input": WarningMessage(
        "not_roi_input",
        "Full CT inputs require validated candidate localization before risk classification.",
        blocking=True,
    ),
    "quality_blocked": WarningMessage(
        "quality_blocked", "Input quality is insufficient for unqualified risk output.", True
    ),
    "checkpoint_missing": WarningMessage(
        "checkpoint_missing", "Model checkpoint is missing; using only configured fallback behavior."
    ),
    "visual_evidence_unavailable": WarningMessage(
        "visual_evidence_unavailable",
        "Optional overlay or heatmap could not be generated; risk output is unchanged.",
    ),
    "heuristic_candidate_detection": WarningMessage(
        "heuristic_candidate_detection",
        "DICOM series candidate localization uses a lung-aware heuristic and must be reviewed before clinical use.",
    ),
    "dicom_candidate_fallback": WarningMessage(
        "dicom_candidate_fallback",
        "No confident connected-component nodule candidate was found; a fallback center crop was analyzed.",
    ),
    "no_dicom_files": WarningMessage(
        "no_dicom_files",
        "No readable DICOM files were provided for 3D series analysis.",
        blocking=True,
    ),
}


def warning(code: str, message: str | None = None, blocking: bool | None = None) -> dict[str, object]:
    base = WARNING_CATALOG.get(code, WarningMessage(code, message or code, bool(blocking)))
    return WarningMessage(
        code=base.code,
        message=message or base.message,
        blocking=base.blocking if blocking is None else blocking,
    ).to_dict()
