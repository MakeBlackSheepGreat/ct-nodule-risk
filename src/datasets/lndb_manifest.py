from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

from src.reports.writers import write_csv
from src.utils.paths import safe_relative_path

LNDB_FIELDNAMES = [
    "case_id",
    "patient_id",
    "nodule_id",
    "input_path",
    "input_type",
    "permitted_use",
    "label",
    "label_source",
    "uncertainty_status",
    "source_dataset",
    "x",
    "y",
    "z",
]

LNDB_LABELED_FIELDNAMES = [
    "sample_id",
    "case_id",
    "patient_id",
    "nodule_id",
    "input_path",
    "input_type",
    "permitted_use",
    "label",
    "label_source",
    "label_value",
    "uncertainty_status",
    "source_dataset",
    "x",
    "y",
    "z",
    "finding_id",
    "row_index",
]


def lndb_case_id(value: str | int) -> str:
    return f"lndb_{int(float(value)):04d}"


def find_lndb_volume(root: str | Path, lndb_id: str | int) -> Path | None:
    dataset_root = Path(root)
    name = f"LNDb-{int(float(lndb_id)):04d}.mhd"
    matches = sorted(dataset_root.rglob(name))
    return matches[0] if matches else None


def build_lndb_test_manifest(root: str | Path, source_csv: str | Path | None = None) -> list[dict[str, Any]]:
    dataset_root = Path(root)
    nodules_csv = Path(source_csv) if source_csv else dataset_root / "testNodules.csv"
    rows: list[dict[str, Any]] = []
    with nodules_csv.open("r", newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        for row in reader:
            lndb_id = row.get("LNDbID", "")
            finding_id = row.get("FindingID", "")
            volume = find_lndb_volume(dataset_root, lndb_id)
            case_id = lndb_case_id(lndb_id)
            rows.append(
                {
                    "case_id": case_id,
                    "patient_id": case_id,
                    "nodule_id": f"{case_id}_finding_{finding_id}",
                    "input_path": safe_relative_path(volume, Path.cwd()) if volume else "",
                    "input_type": "volume_file",
                    "permitted_use": "external_frozen",
                    "label": "",
                    "label_source": "LDNb_test_label_unavailable",
                    "uncertainty_status": "label_missing",
                    "source_dataset": "LDNb",
                    "x": row.get("x", ""),
                    "y": row.get("y", ""),
                    "z": row.get("z", ""),
                }
            )
    return rows


def clean_binary_label_from_score(value: str | int | float | None) -> tuple[str, str]:
    """Map exact LNDb malignancy-style ratings to the project clean-binary labels."""

    if value is None or str(value).strip() == "":
        return "", "label_missing"
    try:
        score = float(value)
    except ValueError:
        return "", "label_parse_failed"
    if score in {1.0, 2.0}:
        return "0", "clean_binary"
    if score in {4.0, 5.0}:
        return "1", "clean_binary"
    return "", "uncertain_or_fractional_label_excluded"


def _candidate_lndb_source(root: Path, source_csv: str | Path | None, label_field: str) -> tuple[Path, str]:
    if source_csv:
        return Path(source_csv), label_field
    all_nods = root / "allNods.csv"
    if all_nods.exists():
        return all_nods, "Malignancy"
    return root / "trainset_csv" / "trainNodules_gt.csv", "Text"


def build_lndb_labeled_manifest(
    root: str | Path,
    source_csv: str | Path | None = None,
    label_field: str = "Malignancy",
    include_uncertain: bool = False,
) -> list[dict[str, Any]]:
    dataset_root = Path(root)
    nodules_csv, resolved_label_field = _candidate_lndb_source(dataset_root, source_csv, label_field)
    rows: list[dict[str, Any]] = []
    with nodules_csv.open("r", newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        for index, row in enumerate(reader):
            lndb_id = row.get("LNDbID", "")
            finding_id = row.get("FindingID", "")
            case_id = lndb_case_id(lndb_id)
            label_value = row.get(resolved_label_field, "")
            label, uncertainty_status = clean_binary_label_from_score(label_value)
            if label not in {"0", "1"} and not include_uncertain:
                continue
            volume = find_lndb_volume(dataset_root, lndb_id)
            sample_id = f"{case_id}_finding_{finding_id}_row_{index:04d}"
            rows.append(
                {
                    "sample_id": sample_id,
                    "case_id": case_id,
                    "patient_id": case_id,
                    "nodule_id": f"{case_id}_finding_{finding_id}",
                    "input_path": safe_relative_path(volume, Path.cwd()) if volume else "",
                    "input_type": "volume_file",
                    "permitted_use": "external_labeled_frozen",
                    "label": label,
                    "label_source": f"LDNb:{nodules_csv.name}:{resolved_label_field}:strict_clean_binary",
                    "label_value": label_value,
                    "uncertainty_status": uncertainty_status,
                    "source_dataset": "LDNb",
                    "x": row.get("x", ""),
                    "y": row.get("y", ""),
                    "z": row.get("z", ""),
                    "finding_id": finding_id,
                    "row_index": str(index),
                }
            )
    return rows


def write_lndb_manifest(path: str | Path, rows: list[dict[str, Any]]) -> Path:
    return write_csv(path, rows, LNDB_FIELDNAMES)


def write_lndb_labeled_manifest(path: str | Path, rows: list[dict[str, Any]]) -> Path:
    return write_csv(path, rows, LNDB_LABELED_FIELDNAMES)


def summarize_lndb_manifest(rows: list[dict[str, Any]]) -> dict[str, Any]:
    missing = sum(1 for row in rows if not row.get("input_path"))
    return {
        "row_count": len(rows),
        "case_count": len({row.get("case_id") for row in rows}),
        "label_availability": "none",
        "permitted_use": "external_frozen",
        "input_type": "volume_file",
        "missing_volume_count": missing,
        "direct_risk_grading": "blocked_until_candidate_localization",
    }


def summarize_lndb_labeled_manifest(rows: list[dict[str, Any]]) -> dict[str, Any]:
    missing = sum(1 for row in rows if not row.get("input_path"))
    label_counts: dict[str, int] = {}
    nodule_labels: dict[str, set[str]] = {}
    for row in rows:
        label = row.get("label", "")
        label_counts[label] = label_counts.get(label, 0) + 1
        nodule_labels.setdefault(row.get("nodule_id", ""), set()).add(label)
    conflicts = sorted(nodule_id for nodule_id, labels in nodule_labels.items() if len(labels - {""}) > 1)
    return {
        "row_count": len(rows),
        "case_count": len({row.get("case_id") for row in rows}),
        "nodule_count": len({row.get("nodule_id") for row in rows}),
        "label_availability": "binary" if {"0", "1"}.issubset(label_counts) else "partial_or_single_class",
        "label_counts": label_counts,
        "permitted_use": "external_labeled_frozen",
        "input_type": "volume_file",
        "missing_volume_count": missing,
        "duplicate_nodule_count": len(rows) - len({row.get("nodule_id") for row in rows}),
        "label_conflict_nodule_count": len(conflicts),
        "label_conflict_examples": conflicts[:10],
        "direct_risk_grading": "blocked_until_candidate_roi_preprocessing",
    }
