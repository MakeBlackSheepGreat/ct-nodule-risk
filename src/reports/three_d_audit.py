from __future__ import annotations

import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from src.reports.writers import write_json, write_markdown

EXPECTED_SHAPE = (1, 64, 128, 128)
EXPECTED_SPACING = (1.0, 1.0, 1.0)


def _read_csv(path: str | Path) -> list[dict[str, str]]:
    with Path(path).open("r", newline="", encoding="utf-8") as f:
        return [dict(row) for row in csv.DictReader(f)]


def _percentiles(values: list[float]) -> dict[str, float] | None:
    if not values:
        return None
    qs = np.percentile(np.asarray(values, dtype=np.float32), [0, 5, 25, 50, 75, 95, 100])
    keys = ["min", "p05", "p25", "median", "p75", "p95", "max"]
    return {key: round(float(value), 6) for key, value in zip(keys, qs, strict=True)}


def _spacing_tuple(row: dict[str, str]) -> tuple[float, float, float] | None:
    try:
        return (
            float(row["spacing_z_mm"]),
            float(row["spacing_y_mm"]),
            float(row["spacing_x_mm"]),
        )
    except (KeyError, TypeError, ValueError):
        return None


def _shape_tuple(row: dict[str, str]) -> tuple[int, int, int, int] | None:
    if row.get("target_shape"):
        parts = [part.strip() for part in row["target_shape"].split(",")]
        if len(parts) == 4 and all(part for part in parts):
            return tuple(int(float(part)) for part in parts)  # type: ignore[return-value]
    try:
        return (1, int(float(row["depth"])), int(float(row["height"])), int(float(row["width"])))
    except (KeyError, TypeError, ValueError):
        return None


def _spacing_profile(rows: list[dict[str, str]]) -> dict[str, Any]:
    profile: dict[str, Any] = {}
    for column in ["spacing_z_mm", "spacing_y_mm", "spacing_x_mm", "original_spacing_z_mm", "original_spacing_y_mm", "original_spacing_x_mm"]:
        values = []
        for row in rows:
            try:
                if row.get(column) not in {None, ""}:
                    values.append(float(row[column]))
            except ValueError:
                continue
        profile[column] = {
            "missing": sum(1 for row in rows if row.get(column) in {None, ""}),
            "unique_count": len(set(round(value, 6) for value in values)),
            "percentiles": _percentiles(values),
        }
    return profile


def _npz_sample_check(rows: list[dict[str, str]], limit: int = 50) -> dict[str, Any]:
    checked = 0
    bad_shape = 0
    bad_range = 0
    bad_label = 0
    missing_mask = 0
    bad_mask_shape = 0
    empty_mask = 0
    flat = 0
    examples: list[dict[str, str]] = []
    for row in rows[:limit]:
        path = Path(row["input_path"])
        if not path.exists():
            examples.append({"sample_id": row.get("sample_id", ""), "issue": "input_path_missing"})
            continue
        with np.load(path, allow_pickle=False) as data:
            image = np.asarray(data["image"], dtype=np.float32)
            mask = np.asarray(data["mask"], dtype=np.uint8) if "mask" in data else None
            metadata = json.loads(str(data["metadata"])) if "metadata" in data else {}
        checked += 1
        if image.shape != EXPECTED_SHAPE:
            bad_shape += 1
            examples.append({"sample_id": row.get("sample_id", ""), "issue": f"bad_image_shape:{image.shape}"})
        if float(image.min()) < -1e-6 or float(image.max()) > 1.0 + 1e-6:
            bad_range += 1
        if str(metadata.get("label")) != str(row.get("label")):
            bad_label += 1
        if mask is None:
            missing_mask += 1
        else:
            if mask.shape != image.shape:
                bad_mask_shape += 1
            if int(mask.sum()) <= 0:
                empty_mask += 1
        if float(image.std()) < 1e-4:
            flat += 1
    return {
        "checked": checked,
        "bad_shape": bad_shape,
        "bad_range": bad_range,
        "bad_label": bad_label,
        "missing_mask": missing_mask,
        "bad_mask_shape": bad_mask_shape,
        "empty_mask": empty_mask,
        "flat_volume": flat,
        "examples": examples[:20],
    }


def _fold_profile(rows: list[dict[str, str]]) -> dict[str, Any]:
    folds = Counter(row.get("fold", "") for row in rows)
    labels = Counter(row.get("label", "") for row in rows)
    fold_labels = {
        fold: dict(Counter(row.get("label", "") for row in rows if row.get("fold") == fold))
        for fold in sorted(folds, key=lambda item: int(item) if str(item).isdigit() else 999)
    }
    patients_by_fold: dict[str, set[str]] = defaultdict(set)
    for row in rows:
        patients_by_fold[row.get("fold", "")].add(row.get("patient_id", ""))
    leaks = []
    fold_names = list(patients_by_fold)
    for index, left in enumerate(fold_names):
        for right in fold_names[index + 1 :]:
            overlap = patients_by_fold[left] & patients_by_fold[right]
            if overlap:
                leaks.append({"left": left, "right": right, "count": len(overlap)})
    return {
        "row_count": len(rows),
        "label_counts": dict(labels),
        "fold_counts": dict(folds),
        "fold_label_counts": fold_labels,
        "patient_count": len({row.get("patient_id", "") for row in rows}),
        "patient_leakage_pairs": leaks,
    }


def _dataset_gates(preprocessed_rows: list[dict[str, str]], dataset_rows: list[dict[str, str]]) -> dict[str, Any]:
    duplicate_paths = [path for path, count in Counter(row.get("input_path", "") for row in dataset_rows).items() if path and count > 1]
    duplicate_samples = [sid for sid, count in Counter(row.get("sample_id", "") for row in dataset_rows).items() if sid and count > 1]
    spacing_values = [_spacing_tuple(row) for row in dataset_rows]
    shape_values = [_shape_tuple(row) for row in dataset_rows]
    coverage_bad = [row.get("sample_id", "") for row in dataset_rows if row.get("coverage_status") != "covered"]
    mask_bad = [
        row.get("sample_id", "")
        for row in dataset_rows
        if row.get("mask_present") not in {"True", "true", "1", True} or int(float(row.get("mask_voxel_count") or 0)) <= 0
    ]
    skipped_reasons = Counter(row.get("warnings", "") or row.get("coverage_status", "") for row in preprocessed_rows if row.get("status") != "processed")
    return {
        "spacing_uniform": bool(dataset_rows) and all(item == EXPECTED_SPACING for item in spacing_values),
        "target_shape_uniform": bool(dataset_rows) and all(item == EXPECTED_SHAPE for item in shape_values),
        "coverage_all_covered": not coverage_bad,
        "mask_all_present_nonempty": not mask_bad,
        "duplicate_input_paths": duplicate_paths[:20],
        "duplicate_sample_ids": duplicate_samples[:20],
        "skipped_reason_counts": dict(skipped_reasons.most_common(20)),
        "bad_coverage_examples": coverage_bad[:20],
        "bad_mask_examples": mask_bad[:20],
    }


def build_3d_audit_report(
    preprocessed_csv: str | Path = "data/processed/metadata/lidc_roi_volume_1mm_preprocessed.csv",
    dataset_csv: str | Path = "data/processed/metadata/lidc_roi_volume_1mm_dataset.csv",
    annotations_csv: str | Path = "data/interim/annotations/lidc_nodules.csv",
) -> dict[str, Any]:
    preprocessed_path = Path(preprocessed_csv)
    dataset_path = Path(dataset_csv)
    annotations_path = Path(annotations_csv)
    missing = [str(path) for path in [preprocessed_path, dataset_path, annotations_path] if not path.exists()]
    if missing:
        return {
            "status": "failed_missing_required_files",
            "spacing_uniform": False,
            "missing_files": missing,
            "preprocessed_csv": str(preprocessed_path),
            "dataset_csv": str(dataset_path),
        }
    preprocessed = _read_csv(preprocessed_path)
    dataset = _read_csv(dataset_path)
    processed = [row for row in preprocessed if row.get("status") == "processed"]
    gates = _dataset_gates(preprocessed, dataset)
    fold_profile = _fold_profile(dataset)
    npz_check = _npz_sample_check(dataset)
    critical_errors = []
    if not gates["spacing_uniform"]:
        critical_errors.append("spacing_uniform_false")
    if not gates["target_shape_uniform"]:
        critical_errors.append("target_shape_not_1x64x128x128")
    if gates["duplicate_input_paths"]:
        critical_errors.append("duplicate_input_path")
    if gates["duplicate_sample_ids"]:
        critical_errors.append("duplicate_sample_id")
    if fold_profile["patient_leakage_pairs"]:
        critical_errors.append("patient_leakage_detected")
    if not gates["coverage_all_covered"]:
        critical_errors.append("coverage_gate_failed")
    if not gates["mask_all_present_nonempty"]:
        critical_errors.append("mask_gate_failed")
    if npz_check["checked"] and any(npz_check[key] for key in ["bad_shape", "bad_range", "bad_label", "missing_mask", "bad_mask_shape", "empty_mask"]):
        critical_errors.append("npz_sample_check_failed")
    status = "passed_formal_3d_gate" if dataset and not critical_errors else "failed_formal_3d_gate"
    return {
        "status": status,
        "preprocessed_csv": str(preprocessed_path),
        "dataset_csv": str(dataset_path),
        "expected_shape": list(EXPECTED_SHAPE),
        "expected_spacing_zyx_mm": list(EXPECTED_SPACING),
        "preprocessed_count": len(preprocessed),
        "processed_count": len(processed),
        "dataset_count": len(dataset),
        "skipped_count": sum(1 for row in preprocessed if row.get("status") != "processed"),
        "spacing_uniform": gates["spacing_uniform"],
        "target_shape_uniform": gates["target_shape_uniform"],
        "dataset_gates": gates,
        "spacing_profile": _spacing_profile(dataset),
        "preprocessed_spacing_profile": _spacing_profile(processed),
        "dataset_profile": fold_profile,
        "npz_sample_check": npz_check,
        "critical_errors": critical_errors,
        "configuration_findings": [
            "Formal 3D route expects 1.0mm z/y/x spacing, contour-derived masks, and shape (1,64,128,128).",
            "MedicalNet pretrained route is blocked unless the official resnet_18_23dataset.pth exists locally.",
            "nnU-Net v2 exact route remains blocked because this ROI dataset is not a full CT supervised segmentation dataset.",
        ],
        "recommendations": [
            "Start 3D fold0 training only when status=passed_formal_3d_gate.",
            "Keep failed/skipped ROI rows in the preprocessing report but exclude them from the formal dataset CSV.",
            "Keep 2.5D ConvNeXt as current mainline until 3D fold0 reports and error analysis justify promotion.",
        ],
    }


def write_3d_audit_report(output_json: str | Path) -> dict[str, Any]:
    report = build_3d_audit_report()
    write_json(output_json, report)
    write_markdown(
        Path(output_json).with_suffix(".md"),
        "3D ROI Data And Model Configuration Audit",
        {
            "Verdict": (
                f"status={report.get('status')}\n"
                f"spacing_uniform={report.get('spacing_uniform')}\n"
                f"dataset_count={report.get('dataset_count', 0)}"
            ),
            "Critical Errors": "\n".join(f"- {item}" for item in report.get("critical_errors", [])) or "- none",
            "Dataset Gates": json.dumps(report.get("dataset_gates", {}), ensure_ascii=False, indent=2),
            "Dataset": json.dumps(report.get("dataset_profile", {}), ensure_ascii=False, indent=2),
            "NPZ Sample Check": json.dumps(report.get("npz_sample_check", {}), ensure_ascii=False, indent=2),
            "Config Findings": "\n".join(f"- {item}" for item in report.get("configuration_findings", [])),
            "Recommendations": "\n".join(f"- {item}" for item in report.get("recommendations", [])),
        },
    )
    return report
