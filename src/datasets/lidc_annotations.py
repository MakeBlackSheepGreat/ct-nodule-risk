from __future__ import annotations

import csv
import hashlib
import statistics
import xml.etree.ElementTree as ET
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from src.utils.paths import ensure_dir, safe_relative_path

LIDC_NS = {"lidc": "http://www.nih.gov"}
CHARACTERISTIC_FIELDS = (
    "subtlety",
    "internalStructure",
    "calcification",
    "sphericity",
    "margin",
    "lobulation",
    "spiculation",
    "texture",
    "malignancy",
)

ANNOTATION_FIELDNAMES = [
    "case_id",
    "patient_id",
    "source_dataset",
    "series_id_hash",
    "study_id_hash",
    "nodule_id",
    "reader_index",
    "raw_nodule_id",
    "malignancy",
    "binary_label",
    "risk_label_3class",
    "uncertainty_status",
    "label_source",
    "roi_count",
    "edge_point_count",
    "center_x",
    "center_y",
    "center_z",
    "bbox_x_min",
    "bbox_x_max",
    "bbox_y_min",
    "bbox_y_max",
    "z_min",
    "z_max",
    "source_xml",
    *CHARACTERISTIC_FIELDS[:-1],
]


def stable_id(prefix: str, value: str | None, length: int = 16) -> str:
    if not value:
        return f"{prefix}_missing"
    digest = hashlib.sha256(value.encode("utf-8")).hexdigest()[:length]
    return f"{prefix}_{digest}"


def label_from_malignancy(value: int | None) -> tuple[int | None, str | None, str]:
    if value in {1, 2}:
        return 0, "low", "clean"
    if value in {4, 5}:
        return 1, "high", "clean"
    if value == 3:
        return None, "medium", "intermediate"
    return None, None, "label_missing"


def text_or_none(element: ET.Element | None) -> str | None:
    if element is None or element.text is None:
        return None
    text = element.text.strip()
    return text or None


def int_or_none(value: str | None) -> int | None:
    if value in {None, ""}:
        return None
    try:
        return int(str(value))
    except ValueError:
        return None


def float_or_none(value: str | None) -> float | None:
    if value in {None, ""}:
        return None
    try:
        return float(str(value))
    except ValueError:
        return None


def load_series_patient_map(metadata_csv: str | Path | None) -> dict[str, dict[str, str]]:
    if not metadata_csv:
        return {}
    path = Path(metadata_csv)
    if not path.exists():
        return {}
    mapping: dict[str, dict[str, str]] = {}
    with path.open("r", newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        for row in reader:
            series_uid = (row.get("SeriesInstanceUID") or "").strip()
            patient = (row.get("PatientID") or "").strip()
            study_uid = (row.get("StudyInstanceUID") or "").strip()
            if series_uid:
                mapping[series_uid] = {
                    "patient_id": stable_id("lidc_patient", patient or series_uid, 12),
                    "study_id_hash": stable_id("study", study_uid, 16),
                }
    return mapping


def _characteristics(nodule: ET.Element) -> dict[str, int | None]:
    char = nodule.find("lidc:characteristics", LIDC_NS)
    values: dict[str, int | None] = {}
    for name in CHARACTERISTIC_FIELDS:
        values[name] = int_or_none(text_or_none(char.find(f"lidc:{name}", LIDC_NS) if char is not None else None))
    return values


def _roi_geometry(nodule: ET.Element) -> dict[str, Any]:
    xs: list[float] = []
    ys: list[float] = []
    zs: list[float] = []
    roi_count = 0
    for roi in nodule.findall("lidc:roi", LIDC_NS):
        roi_count += 1
        z_value = float_or_none(text_or_none(roi.find("lidc:imageZposition", LIDC_NS)))
        if z_value is not None:
            zs.append(z_value)
        for point in roi.findall("lidc:edgeMap", LIDC_NS):
            x_value = float_or_none(text_or_none(point.find("lidc:xCoord", LIDC_NS)))
            y_value = float_or_none(text_or_none(point.find("lidc:yCoord", LIDC_NS)))
            if x_value is not None:
                xs.append(x_value)
            if y_value is not None:
                ys.append(y_value)
    edge_count = min(len(xs), len(ys))
    return {
        "roi_count": roi_count,
        "edge_point_count": edge_count,
        "center_x": round(statistics.fmean(xs), 3) if xs else None,
        "center_y": round(statistics.fmean(ys), 3) if ys else None,
        "center_z": round(statistics.fmean(zs), 3) if zs else None,
        "bbox_x_min": min(xs) if xs else None,
        "bbox_x_max": max(xs) if xs else None,
        "bbox_y_min": min(ys) if ys else None,
        "bbox_y_max": max(ys) if ys else None,
        "z_min": min(zs) if zs else None,
        "z_max": max(zs) if zs else None,
    }


def parse_lidc_xml(
    xml_path: str | Path,
    series_patient_map: dict[str, dict[str, str]] | None = None,
    root_dir: str | Path | None = None,
) -> list[dict[str, Any]]:
    path = Path(xml_path)
    tree = ET.parse(path)
    root = tree.getroot()
    header = root.find("lidc:ResponseHeader", LIDC_NS)
    series_uid = text_or_none(header.find("lidc:SeriesInstanceUid", LIDC_NS) if header is not None else None)
    study_uid = text_or_none(header.find("lidc:StudyInstanceUID", LIDC_NS) if header is not None else None)
    series_map = series_patient_map or {}
    mapped = series_map.get(series_uid or "", {})
    patient_id = mapped.get("patient_id") or stable_id("lidc_patient", series_uid or path.stem, 12)
    case_id = stable_id("lidc_case", series_uid or path.stem, 16)
    study_id_hash = mapped.get("study_id_hash") or stable_id("study", study_uid, 16)
    source_xml = safe_relative_path(path, root_dir or Path.cwd())

    rows: list[dict[str, Any]] = []
    for reader_index, session in enumerate(root.findall("lidc:readingSession", LIDC_NS), start=1):
        for nodule in session.findall("lidc:unblindedReadNodule", LIDC_NS):
            raw_nodule_id = text_or_none(nodule.find("lidc:noduleID", LIDC_NS)) or "unknown"
            characteristics = _characteristics(nodule)
            malignancy = characteristics.pop("malignancy")
            binary_label, risk_label_3class, uncertainty_status = label_from_malignancy(malignancy)
            geometry = _roi_geometry(nodule)
            rows.append(
                {
                    "case_id": case_id,
                    "patient_id": patient_id,
                    "source_dataset": "LIDC-IDRI",
                    "series_id_hash": stable_id("series", series_uid, 16),
                    "study_id_hash": study_id_hash,
                    "nodule_id": f"{case_id}_r{reader_index}_n{raw_nodule_id}",
                    "reader_index": reader_index,
                    "raw_nodule_id": raw_nodule_id,
                    "malignancy": malignancy,
                    "binary_label": binary_label,
                    "risk_label_3class": risk_label_3class,
                    "uncertainty_status": uncertainty_status,
                    "label_source": "LIDC_reader_malignancy",
                    **geometry,
                    "source_xml": source_xml,
                    **characteristics,
                }
            )
    return rows


def extract_lidc_annotations(
    xml_root: str | Path,
    metadata_csv: str | Path | None = None,
    limit: int | None = None,
    root_dir: str | Path | None = None,
) -> list[dict[str, Any]]:
    series_map = load_series_patient_map(metadata_csv)
    paths = sorted(Path(xml_root).rglob("*.xml"))
    if limit is not None:
        paths = paths[:limit]
    rows: list[dict[str, Any]] = []
    for path in paths:
        rows.extend(parse_lidc_xml(path, series_map, root_dir=root_dir))
    return rows


def write_annotations_csv(path: str | Path, rows: Iterable[dict[str, Any]]) -> Path:
    output = Path(path)
    ensure_dir(output.parent)
    with output.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=ANNOTATION_FIELDNAMES, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({name: "" if row.get(name) is None else row.get(name) for name in ANNOTATION_FIELDNAMES})
    return output


def summarize_annotations(rows: list[dict[str, Any]]) -> dict[str, Any]:
    clean = sum(1 for row in rows if row.get("uncertainty_status") == "clean")
    low = sum(1 for row in rows if row.get("binary_label") == 0)
    high = sum(1 for row in rows if row.get("binary_label") == 1)
    return {
        "row_count": len(rows),
        "patient_count": len({row.get("patient_id") for row in rows if row.get("patient_id")}),
        "case_count": len({row.get("case_id") for row in rows if row.get("case_id")}),
        "clean_binary_count": clean,
        "low_risk_count": low,
        "high_risk_count": high,
        "intermediate_count": sum(1 for row in rows if row.get("uncertainty_status") == "intermediate"),
        "label_missing_count": sum(1 for row in rows if row.get("uncertainty_status") == "label_missing"),
    }
