from __future__ import annotations

import argparse
import base64
import shutil
import sys
import time
from pathlib import Path
from typing import Annotated, Any

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from app.runtime import (
    DEFAULT_CONFIG,
    DEFAULT_DICOM_CASE_ID,
    _cached_dicom_report,
    _prepare_dicom_source,
    load_dicom_demo_cases,
)
from src.engine.inference import CTNoduleInferenceService
from src.utils.paths import ensure_dir

APP_STATE: dict[str, Any] = {"config": DEFAULT_CONFIG, "service": None}


def _service() -> CTNoduleInferenceService:
    service = APP_STATE.get("service")
    if service is None:
        service = CTNoduleInferenceService.from_config(str(APP_STATE["config"]))
        APP_STATE["service"] = service
    return service


def _runtime_payload(service: CTNoduleInferenceService) -> dict[str, Any]:
    runtime = service.runtime
    return {
        "model_version": str(runtime.get("model_version", service.model_version)),
        "threshold": float(runtime.get("threshold", service.threshold)),
        "input_channels": int(runtime.get("input_channels", runtime.get("channels", 5))),
        "model_members": len(runtime.get("model_members") or []),
        "mask_channel_enabled": bool(runtime.get("classification_mask_channel_enabled", False)),
        "segmentation_enabled": bool(runtime.get("segmentation_enabled", False)),
        "gradcam_enabled": bool(runtime.get("gradcam_enabled", False)),
        "classification_note": str(runtime.get("classification_note", "")),
    }


def _image_data_uri(path: str | None) -> str | None:
    if not path:
        return None
    image_path = Path(path)
    if not image_path.exists() or not image_path.is_file():
        return None
    suffix = image_path.suffix.lower()
    mime = "image/jpeg" if suffix in {".jpg", ".jpeg"} else "image/png"
    try:
        encoded = base64.b64encode(image_path.read_bytes()).decode("ascii")
    except OSError:
        return None
    return f"data:{mime};base64,{encoded}"


def _primary_candidate(result: dict[str, Any]) -> dict[str, Any]:
    candidates = result.get("candidate_results") or []
    primary_id = result.get("primary_candidate_id")
    for candidate in candidates:
        if primary_id and candidate.get("candidate_id") == primary_id:
            return candidate
    return candidates[0] if candidates else {}


def _result_payload(result: dict[str, Any]) -> dict[str, Any]:
    primary = _primary_candidate(result)
    candidate_preview = primary.get("preview_path") or result.get("primary_preview_path")
    mask_preview = primary.get("segmentation_preview_path") or primary.get("mask_preview_path")
    heatmap_preview = primary.get("heatmap_preview_path")
    return {
        "result": result,
        "visuals": {
            "main": _image_data_uri(candidate_preview),
            "mask": _image_data_uri(mask_preview),
            "heatmap": _image_data_uri(heatmap_preview),
        },
        "report_available": bool(result.get("report_path") and Path(str(result["report_path"])).exists()),
    }


def _demo_cases_payload() -> list[dict[str, str]]:
    return [
        {
            "case_id": case["case_id"],
            "label": case.get("label") or case["case_id"],
            "input_path": case.get("input_path", ""),
        }
        for case in load_dicom_demo_cases()
    ]


def _save_upload_files(files: list[UploadFile]) -> Path:
    upload_root = ensure_dir(Path("artifacts/web_uploads") / f"upload_{int(time.time() * 1000)}")
    saved: list[Path] = []
    for index, file in enumerate(files):
        raw_name = Path(file.filename or f"upload_{index}.dcm").name
        if not raw_name.lower().endswith(".dcm"):
            raw_name = f"{raw_name}.dcm"
        destination = upload_root / f"{index:04d}_{raw_name}"
        with destination.open("wb") as output:
            shutil.copyfileobj(file.file, output)
        saved.append(destination)
    return _prepare_dicom_source(saved)


def create_app(config: str = DEFAULT_CONFIG) -> FastAPI:
    APP_STATE["config"] = config
    APP_STATE["service"] = None
    app = FastAPI(title="CT Nodule Risk API", version="1.0.0")
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["http://127.0.0.1:5173", "http://localhost:5173"],
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.get("/api/health")
    def health() -> dict[str, Any]:
        service = _service()
        return {"status": "ok", "runtime": _runtime_payload(service)}

    @app.get("/api/demo-cases")
    def demo_cases() -> dict[str, Any]:
        return {"cases": _demo_cases_payload(), "default_case_id": DEFAULT_DICOM_CASE_ID}

    @app.post("/api/analyze/demo/{case_id}")
    def analyze_demo(case_id: str) -> dict[str, Any]:
        service = _service()
        case = next((item for item in load_dicom_demo_cases() if item.get("case_id") == case_id), None)
        if case is None:
            raise HTTPException(status_code=404, detail=f"Unknown demo case: {case_id}")
        cached = _cached_dicom_report(case_id, input_path=case.get("input_path"))
        if cached:
            return _result_payload(cached)
        result = service.diagnose_dicom_series(Path(case["input_path"]))
        return _result_payload(result)

    @app.post("/api/analyze/dicom")
    def analyze_dicom(files: Annotated[list[UploadFile], File(...)]) -> dict[str, Any]:
        if not files:
            raise HTTPException(status_code=400, detail="No DICOM files uploaded")
        service = _service()
        try:
            source = _save_upload_files(files)
            result = service.diagnose_dicom_series(source)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return _result_payload(result)

    @app.get("/api/report")
    def download_report(path: str) -> FileResponse:
        report_path = Path(path)
        if not report_path.exists() or report_path.suffix.lower() != ".json":
            raise HTTPException(status_code=404, detail="Report not found")
        return FileResponse(report_path, media_type="application/json", filename=report_path.name)

    frontend_dist = Path("frontend/dist")
    if frontend_dist.exists():
        app.mount("/", StaticFiles(directory=frontend_dist, html=True), name="frontend")
    return app


app = create_app(DEFAULT_CONFIG)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    import uvicorn

    uvicorn.run(create_app(args.config), host=args.host, port=args.port)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
