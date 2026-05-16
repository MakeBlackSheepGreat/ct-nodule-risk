import csv
from pathlib import Path

import numpy as np

from src.features.radiomics import extract_radiomics_features
from src.models.radiomics_baseline import train_radiomics_baseline


def _make_npz(path: Path, value: float) -> None:
    np.savez_compressed(path, image=np.full((3, 8, 8), value, dtype=np.float32))


def test_radiomics_extraction_and_baseline_dry_run(tmp_path: Path):
    roi_a = tmp_path / "a.npz"
    roi_b = tmp_path / "b.npz"
    _make_npz(roi_a, 0.2)
    _make_npz(roi_b, 0.8)
    dataset = tmp_path / "dataset.csv"
    with dataset.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["case_id", "patient_id", "nodule_id", "input_path", "preview_path", "input_type", "label"],
        )
        writer.writeheader()
        writer.writerow({"case_id": "c1", "patient_id": "p1", "nodule_id": "n1", "input_path": roi_a, "label": "0"})
        writer.writerow({"case_id": "c2", "patient_id": "p2", "nodule_id": "n2", "input_path": roi_b, "label": "1"})
    features = tmp_path / "features.csv"
    summary = extract_radiomics_features(dataset, features)
    assert summary["row_count"] == 2
    config = tmp_path / "radiomics.yml"
    config.write_text(
        f"model:\n  family: radiomics_logreg\n  random_state: 42\n"
        f"data:\n  features_csv: {features.as_posix()}\n"
        f"training:\n  max_iter: 100\n  class_weight: balanced\n",
        encoding="utf-8",
    )
    report = train_radiomics_baseline(config, tmp_path / "report.json", dry_run=True)
    assert report["status"] == "dry_run"
    assert report["metrics"]["auc"] == 1.0
