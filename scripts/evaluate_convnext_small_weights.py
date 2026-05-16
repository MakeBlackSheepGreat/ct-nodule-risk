from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.metrics.calibration import apply_calibration
from src.metrics.classification import binary_metrics
from src.models.classifier import TimmRoiClassifier


def _load_manifest(path: Path) -> tuple[list[dict[str, str]], list[int]]:
    rows: list[dict[str, str]] = []
    labels: list[int] = []
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            if row.get("input_type") != "roi_npz":
                continue
            rows.append(row)
            labels.append(int(row["label"]))
    return rows, labels


def _weight_summary(name: str, weights: np.ndarray, scores: np.ndarray, labels: list[int], threshold: float, calibration):
    combined = np.average(scores, axis=0, weights=weights)
    calibrated = apply_calibration(combined, calibration)
    metrics = binary_metrics(labels, calibrated, threshold=threshold)
    return {
        "scheme": name,
        "weights": [float(value) for value in weights.tolist()],
        "metrics": metrics,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Probe simple ConvNeXt-Small ensemble weight schemes.")
    parser.add_argument("--config", default="configs/inference/demo.yml")
    parser.add_argument("--manifest", default="data/processed/metadata/lndb_labeled_roi_preprocessed.csv")
    parser.add_argument("--output", default="artifacts/reports/convnext_small_weight_probe.json")
    args = parser.parse_args()

    root = Path.cwd()
    config_path = root / args.config
    manifest_path = root / args.manifest
    output_path = root / args.output

    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    runtime = config["runtime"]
    tta_views = runtime.get("tta_views") or [{"name": "identity", "crop_pct": 1.0}]
    threshold = float(runtime.get("threshold", 0.5))
    calibration = runtime.get("calibration")

    rows, labels = _load_manifest(manifest_path)
    input_paths = [root / row["input_path"] for row in rows]

    fold_summary_path = root / "artifacts/reports/convnext_small_5fold_summary.json"
    fold_summary = json.loads(fold_summary_path.read_text(encoding="utf-8"))
    fold_stats = {int(item["fold"]): item for item in fold_summary["folds"]}

    member_specs = runtime["model_members"]
    member_scores: list[list[float]] = []
    member_names: list[str] = []
    for member in member_specs:
        print(f"scoring {member['id']} ...")
        classifier = TimmRoiClassifier(
            checkpoint_path=member["checkpoint_path"],
            timm_name=member["timm_name"],
            channels=int(member.get("channels", 5)),
            device_policy=str(runtime.get("device_policy", "auto")),
        )
        member_names.append(member["id"])
        scores_for_member = []
        for input_path in input_paths:
            scores_for_member.append(float(classifier.predict_proba(input_path, tta_views=tta_views)))
        member_scores.append(scores_for_member)
        del classifier

    scores = np.asarray(member_scores, dtype=np.float64)
    equal_weights = np.ones(scores.shape[0], dtype=np.float64)
    fold_auc_weights = np.asarray([fold_stats[int(member["fold"])]["auc"] for member in member_specs], dtype=np.float64)
    best_epoch_auc_weights = np.asarray(
        [fold_stats[int(member["fold"])]["best_epoch_auc"] for member in member_specs],
        dtype=np.float64,
    )
    inverse_fold_rank_weights = np.asarray(
        [1.0 / (1.0 + int(member["fold"])) for member in member_specs],
        dtype=np.float64,
    )

    schemes = [
        _weight_summary("equal", equal_weights / equal_weights.sum(), scores, labels, threshold, calibration),
        _weight_summary("fold_auc", fold_auc_weights / fold_auc_weights.sum(), scores, labels, threshold, calibration),
        _weight_summary(
            "best_epoch_auc",
            best_epoch_auc_weights / best_epoch_auc_weights.sum(),
            scores,
            labels,
            threshold,
            calibration,
        ),
        _weight_summary(
            "inverse_fold_rank",
            inverse_fold_rank_weights / inverse_fold_rank_weights.sum(),
            scores,
            labels,
            threshold,
            calibration,
        ),
    ]

    payload = {
        "config_path": str(config_path),
        "manifest_path": str(manifest_path),
        "threshold": threshold,
        "calibration": calibration,
        "member_names": member_names,
        "member_score_shape": list(scores.shape),
        "schemes": schemes,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
