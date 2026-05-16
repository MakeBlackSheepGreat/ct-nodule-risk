from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
from typing import Any

from src.datasets.demo_cases import load_demo_cases
from src.engine.inference import CTNoduleInferenceService
from src.preprocess.dicom_series import normalize_uploaded_dicom_files
from src.utils.paths import ensure_dir

DEFAULT_CONFIG = "configs/inference/demo.yml"
DEFAULT_ROI_DEMO_MANIFEST = "data/interim/demo/demo_cases.example.csv"
DEFAULT_DICOM_DEMO_MANIFEST = "data/interim/demo/dicom_demo_cases.example.csv"
DEFAULT_DICOM_CASE_ID = "lidc_idri_0001"


def analyze_file(path: str | Path, config: str = DEFAULT_CONFIG) -> dict[str, Any]:
    service = CTNoduleInferenceService.from_config(config)
    return service.diagnose(path).to_dict()


def analyze_demo_case(
    case_id: str,
    config: str = DEFAULT_CONFIG,
    manifest: str | Path = DEFAULT_ROI_DEMO_MANIFEST,
) -> dict[str, Any]:
    package = load_demo_cases(manifest)
    row = next((item for item in package.case_list if item.get("case_id") == case_id), None)
    if row is None:
        raise ValueError(f"unknown demo case: {case_id}")
    return analyze_file(row["input_path"], config=config)


def _uploaded_paths(value: Any) -> list[Path]:
    if value is None:
        return []
    if isinstance(value, str | Path):
        return [Path(value)]
    if isinstance(value, dict):
        nested = value.get("files") or value.get("file")
        if nested is not None:
            return _uploaded_paths(nested)
        candidates = [value.get("path"), value.get("name"), value.get("orig_name")]
        return [Path(str(item)) for item in candidates if item and Path(str(item)).exists()]
    if isinstance(value, list | tuple):
        paths: list[Path] = []
        for item in value:
            paths.extend(_uploaded_paths(item))
        return paths
    path_attr = getattr(value, "path", None)
    name_attr = getattr(value, "name", None)
    if path_attr and Path(str(path_attr)).exists():
        return [Path(str(path_attr))]
    if name_attr and Path(str(name_attr)).exists():
        return [Path(str(name_attr))]
    return [Path(str(value))]


def _hash_paths(paths: list[Path]) -> str:
    digest = hashlib.sha1()
    for path in sorted(paths, key=lambda item: str(item)):
        digest.update(str(path).encode("utf-8", errors="ignore"))
        if path.exists() and path.is_file():
            stat = path.stat()
            digest.update(str(stat.st_size).encode())
            digest.update(str(stat.st_mtime_ns).encode())
    return digest.hexdigest()[:24]


def _prepare_dicom_source(paths: list[Path]) -> Path:
    existing = [path for path in paths if path.exists()]
    if not existing:
        raise FileNotFoundError("no uploaded DICOM files found")
    if len(existing) == 1 and existing[0].is_dir():
        return existing[0]

    files: list[Path] = []
    for path in existing:
        if path.is_dir():
            files.extend(sorted(child for child in path.rglob("*") if child.is_file()))
        elif path.is_file():
            files.append(path)

    dcm_files = [path for path in files if path.suffix.lower() == ".dcm"]
    if not dcm_files:
        raise FileNotFoundError("no .dcm files found")

    upload_dir = ensure_dir(Path("artifacts/dicom_uploads") / f"upload_{_hash_paths(dcm_files)}")
    return normalize_uploaded_dicom_files(dcm_files, upload_dir)


def analyze_dicom_series_path(path: str | Path, config: str = DEFAULT_CONFIG) -> dict[str, Any]:
    service = CTNoduleInferenceService.from_config(config)
    source = _prepare_dicom_source([Path(path)])
    return service.diagnose_dicom_series(source)


def _primary_candidate(result: dict[str, Any]) -> dict[str, Any]:
    candidates = result.get("candidate_results") or []
    primary_id = result.get("primary_candidate_id")
    for candidate in candidates:
        if primary_id and candidate.get("candidate_id") == primary_id:
            return candidate
    return candidates[0] if candidates else {}


def _path_if_exists(value: Any) -> str | None:
    if value and Path(str(value)).exists():
        return str(Path(str(value)).resolve())
    return None


def _preview_path(result: dict[str, Any]) -> str | None:
    primary_preview = result.get("primary_preview_path")
    if primary_preview and Path(primary_preview).exists():
        return str(primary_preview)
    for candidate in result.get("candidate_results") or []:
        preview = candidate.get("preview_path")
        if preview and Path(preview).exists():
            return str(preview)
    return None


def _visual_paths(result: dict[str, Any]) -> tuple[str | None, str | None, str | None]:
    primary = _primary_candidate(result)
    candidate_path = _path_if_exists(primary.get("preview_path")) or _preview_path(result)
    mask_path = _path_if_exists(primary.get("segmentation_preview_path")) or _path_if_exists(
        primary.get("mask_preview_path")
    )
    heatmap_path = _path_if_exists(primary.get("heatmap_preview_path"))
    return candidate_path, mask_path, heatmap_path


def _cached_dicom_report(
    case_id: str = DEFAULT_DICOM_CASE_ID,
    *,
    input_path: str | Path | None = None,
) -> dict[str, Any] | None:
    candidates = [Path("artifacts/reports") / f"dicom_series_{case_id}.json"]
    if input_path:
        input_string = str(input_path)
        path_hash = hashlib.sha1(input_string.encode("utf-8", errors="ignore")).hexdigest()[:24]
        candidates.append(Path("artifacts/reports") / f"dicom_series_{path_hash}.json")
        candidates.append(Path("artifacts/reports") / f"dicom_series_{Path(input_path).name}.json")
        candidates.append(Path("artifacts/reports") / f"dicom_series_{Path(input_path).stem.replace(' ', '_')}.json")

    report_path = next((path for path in candidates if path.exists()), candidates[0])
    if not report_path.exists():
        return None

    try:
        report = json.loads(report_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None

    candidate_path, mask_path, heatmap_path = _visual_paths(report)
    if not candidate_path:
        return None

    report["report_path"] = str(report_path)
    primary = _primary_candidate(report)
    if mask_path and not primary.get("segmentation_preview_path"):
        primary["segmentation_preview_path"] = mask_path
    if heatmap_path and not primary.get("heatmap_preview_path"):
        primary["heatmap_preview_path"] = heatmap_path
    return report


def _export_report_payload(report_path: str | Path | None) -> tuple[str | None, str, bool]:
    if report_path and Path(str(report_path)).exists():
        return str(report_path), '<div class="export-status ok">报告 JSON 已准备，可点击下方文件下载。</div>', True
    return None, '<div class="export-status warn">暂无可导出的报告，请先完成一次 DICOM 分析。</div>', False


def load_dicom_demo_cases(path: str | Path = DEFAULT_DICOM_DEMO_MANIFEST) -> list[dict[str, str]]:
    manifest = Path(path)
    cases: list[dict[str, str]] = []
    if manifest.exists():
        with manifest.open("r", newline="", encoding="utf-8-sig") as file:
            for row in csv.DictReader(file):
                input_path = row.get("input_path", "")
                if input_path and Path(input_path).exists():
                    cases.append(row)

    fallback_cases = [
        {
            "case_id": "ui_dicom_fixture",
            "label": "合成 DICOM 示例",
            "input_path": "artifacts/tmp/ui_dicom_fixture",
        },
        {
            "case_id": "lidc_idri_0001",
            "label": "LIDC-IDRI-0001 本地 133 张 DICOM 序列",
            "input_path": (
                "LIDC-IDRI/lidc_idri/LIDC-IDRI-0001/"
                "1.3.6.1.4.1.14519.5.2.1.6279.6001.298806137288633453246975630178/"
                "1.3.6.1.4.1.14519.5.2.1.6279.6001.179049373636438705059720603192"
            ),
        },
    ]
    known = {case.get("case_id") for case in cases}
    for case in fallback_cases:
        if case["case_id"] not in known and Path(case["input_path"]).exists():
            cases.append(case)
    return cases


_load_dicom_demo_cases = load_dicom_demo_cases
