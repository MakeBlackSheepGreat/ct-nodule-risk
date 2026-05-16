from __future__ import annotations

import csv
import math
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from src.reports.writers import write_csv, write_json
from src.utils.config import load_yaml
from src.utils.paths import ensure_dir, safe_relative_path

RADIOMICS_COLUMNS = [
    "case_id",
    "patient_id",
    "nodule_id",
    "label",
    "split",
    "fold",
    "source_path",
    "feature_mean",
    "feature_std",
    "feature_min",
    "feature_max",
    "feature_p10",
    "feature_p90",
    "feature_energy",
    "feature_entropy",
    "feature_area_nonzero",
]


def _load_roi_array(path: str | Path) -> np.ndarray:
    p = Path(path)
    if p.suffix.lower() == ".npz":
        with np.load(p, allow_pickle=False) as data:
            return np.asarray(data["image"], dtype=np.float32)
    with Image.open(p) as image:
        return np.asarray(image.convert("L"), dtype=np.float32) / 255.0


def extract_basic_radiomics(path: str | Path) -> dict[str, float]:
    array = _load_roi_array(path)
    flat = array.astype(np.float32).ravel()
    hist, _ = np.histogram(flat, bins=32, range=(float(flat.min()), float(flat.max()) if flat.max() > flat.min() else 1.0))
    probabilities = hist.astype(np.float64)
    probabilities = probabilities / probabilities.sum() if probabilities.sum() else probabilities
    entropy = -sum(float(p) * math.log(float(p), 2) for p in probabilities if p > 0)
    return {
        "feature_mean": float(flat.mean()),
        "feature_std": float(flat.std()),
        "feature_min": float(flat.min()),
        "feature_max": float(flat.max()),
        "feature_p10": float(np.percentile(flat, 10)),
        "feature_p90": float(np.percentile(flat, 90)),
        "feature_energy": float(np.square(flat).mean()),
        "feature_entropy": entropy,
        "feature_area_nonzero": float(np.count_nonzero(flat) / flat.size) if flat.size else 0.0,
    }


def extract_radiomics_features(dataset_csv: str | Path, output_csv: str | Path, limit: int | None = None) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    skipped: list[dict[str, str]] = []
    with Path(dataset_csv).open("r", newline="", encoding="utf-8") as f:
        for index, row in enumerate(csv.DictReader(f)):
            if limit is not None and index >= limit:
                break
            input_path = Path(row.get("input_path", ""))
            if not input_path.is_absolute():
                input_path = Path.cwd() / input_path
            try:
                features = extract_basic_radiomics(input_path)
            except Exception as exc:
                skipped.append({"case_id": row.get("case_id", ""), "reason": str(exc)})
                continue
            rows.append(
                {
                    "case_id": row.get("case_id", ""),
                    "patient_id": row.get("patient_id", ""),
                    "nodule_id": row.get("nodule_id", ""),
                    "label": row.get("label", row.get("binary_label", "")),
                    "split": row.get("split", ""),
                    "fold": row.get("fold", ""),
                    "source_path": safe_relative_path(input_path),
                    **features,
                }
            )
    write_csv(output_csv, rows, RADIOMICS_COLUMNS)
    summary = {"row_count": len(rows), "skipped_count": len(skipped), "skipped": skipped[:20], "output_csv": safe_relative_path(output_csv)}
    write_json(Path(output_csv).with_suffix(".summary.json"), summary)
    return summary


def extract_from_config(config_path: str | Path, limit: int | None = None) -> dict[str, Any]:
    config = load_yaml(config_path)
    data = config.get("data", {})
    dataset_csv = data.get("roi_dataset_csv", "data/processed/metadata/lidc_roi_dataset.csv")
    output_csv = data.get("features_csv", "data/processed/radiomics/lidc_radiomics.csv")
    ensure_dir(Path(output_csv).parent)
    return extract_radiomics_features(dataset_csv, output_csv, limit=limit)
