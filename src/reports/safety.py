from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from src.utils.warnings import DISCLAIMER_TEXT

PHI_KEYS = {
    "PatientName",
    "PatientID",
    "PatientBirthDate",
    "AccessionNumber",
    "StudyInstanceUID",
    "SeriesInstanceUID",
    "ReferringPhysicianName",
    "InstitutionName",
}

WINDOWS_ABS_PATH = re.compile(r"[A-Za-z]:\\[^\\/:*?\"<>|\r\n]+")


def redact_value(value: Any) -> Any:
    if isinstance(value, dict):
        return {k: ("<redacted>" if k in PHI_KEYS else redact_value(v)) for k, v in value.items()}
    if isinstance(value, list):
        return [redact_value(v) for v in value]
    if isinstance(value, str):
        value = WINDOWS_ABS_PATH.sub("<local-path>", value)
        if "\\" in value and Path(value).is_absolute():
            return "<local-path>"
    return value


def assert_no_phi(record: dict[str, Any]) -> None:
    forbidden = PHI_KEYS.intersection(record.keys())
    if forbidden:
        raise ValueError(f"PHI fields are not allowed: {sorted(forbidden)}")


def disclaimer() -> str:
    return DISCLAIMER_TEXT
