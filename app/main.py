"""FastAPI launcher for the React demo.

The active demo is now a frontend/backend split:
- `app.api` exposes the HTTP API and serves the built React bundle when present.
- `frontend/` owns the TypeScript React UI.
- `app.runtime` keeps the Python inference helpers used by both API routes and tests.

This module intentionally stays thin so UI state cannot drift into the Python
entrypoint. It also re-exports the helper names that existing tests and scripts
import from `app.main`.
"""

from __future__ import annotations

import sys
from pathlib import Path

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.api import app, create_app, main
from app.runtime import (
    DEFAULT_CONFIG,
    DEFAULT_DICOM_CASE_ID,
    DEFAULT_DICOM_DEMO_MANIFEST,
    DEFAULT_ROI_DEMO_MANIFEST,
    _cached_dicom_report,
    _export_report_payload,
    _prepare_dicom_source,
    _uploaded_paths,
    analyze_demo_case,
    analyze_dicom_series_path,
    analyze_file,
    load_dicom_demo_cases,
)
from src.engine.inference import CTNoduleInferenceService

APP_KIND = "fastapi-react"

__all__ = [
    "APP_KIND",
    "DEFAULT_CONFIG",
    "DEFAULT_DICOM_CASE_ID",
    "DEFAULT_DICOM_DEMO_MANIFEST",
    "DEFAULT_ROI_DEMO_MANIFEST",
    "CTNoduleInferenceService",
    "_cached_dicom_report",
    "_export_report_payload",
    "_prepare_dicom_source",
    "_uploaded_paths",
    "analyze_demo_case",
    "analyze_dicom_series_path",
    "analyze_file",
    "app",
    "create_app",
    "load_dicom_demo_cases",
    "main",
]


if __name__ == "__main__":
    raise SystemExit(main())
