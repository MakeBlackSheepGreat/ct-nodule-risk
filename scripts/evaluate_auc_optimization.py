from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.metrics.classification import binary_metrics
from src.reports.writers import write_csv, write_json, write_markdown
from src.utils.config import load_yaml


def _load_rows(dataset_csv: str | Path, fold: int | str) -> list[dict[str, Any]]:
    with Path(dataset_csv).open("r", newline="", encoding="utf-8") as f:
        rows = [dict(row) for row in csv.DictReader(f)]
    return [
        row
        for row in rows
        if row.get("fold") == str(fold)
        and row.get("label") in {"0", "1"}
        and Path(row.get("input_path", "")).exists()
    ]


def _load_checkpoint_model(member: dict[str, Any], device: str):
    import timm
    import torch

    checkpoint = torch.load(member["checkpoint_path"], map_location="cpu")
    channels = int(checkpoint.get("channels", member.get("channels", 5)))
    timm_name = checkpoint.get("timm_model_name", member["timm_name"])
    model = timm.create_model(timm_name, pretrained=False, in_chans=channels, num_classes=2)
    model.load_state_dict(checkpoint["state_dict"])
    model.to(device)
    model.eval()
    return model, channels, timm_name


def _load_image(path: str | Path, channels: int) -> np.ndarray:
    with np.load(path, allow_pickle=False) as data:
        image = np.asarray(data["image"], dtype=np.float32)
    if image.ndim == 2:
        image = image[None, :, :]
    if image.shape[0] < channels:
        image = np.concatenate([image, np.repeat(image[-1:], channels - image.shape[0], axis=0)], axis=0)
    elif image.shape[0] > channels:
        start = max(0, (image.shape[0] - channels) // 2)
        image = image[start : start + channels]
    return image.astype(np.float32)


def _apply_tta(batch, transform: str):
    if transform == "identity":
        return batch
    if transform == "hflip":
        return batch.flip(-1)
    if transform == "vflip":
        return batch.flip(-2)
    raise ValueError(f"Unsupported TTA transform: {transform}")


def _predict_member(member: dict[str, Any], rows: list[dict[str, Any]], batch_size: int, transforms: list[str], device: str) -> dict[str, Any]:
    import torch

    model, channels, timm_name = _load_checkpoint_model(member, device)
    scores: list[float] = []
    for start in range(0, len(rows), batch_size):
        chunk = rows[start : start + batch_size]
        images = np.stack([_load_image(row["input_path"], channels) for row in chunk], axis=0)
        tensor = torch.from_numpy(images).to(device)
        tta_scores = []
        with torch.no_grad():
            for transform in transforms:
                logits = model(_apply_tta(tensor, transform))
                probabilities = torch.softmax(logits, dim=1)[:, 1]
                tta_scores.append(probabilities.detach().cpu().numpy())
        scores.extend(np.mean(np.stack(tta_scores, axis=0), axis=0).tolist())
    return {
        "id": member["id"],
        "display_name": member.get("display_name", member["id"]),
        "timm_name": timm_name,
        "checkpoint_path": member["checkpoint_path"],
        "scores": scores,
    }


def _row_for_result(result_id: str, display_name: str, y_true: list[int], y_score: list[float], kind: str, members: list[str]) -> dict[str, Any]:
    metrics = binary_metrics(y_true, y_score, threshold=0.5)
    return {
        "id": result_id,
        "display_name": display_name,
        "kind": kind,
        "members": ",".join(members),
        "auc": metrics.get("auc"),
        "accuracy": metrics.get("accuracy"),
        "sensitivity": metrics.get("sensitivity"),
        "specificity": metrics.get("specificity"),
        "precision": metrics.get("precision"),
        "f1": metrics.get("f1"),
        "confusion_matrix": metrics.get("confusion_matrix"),
    }


def _fmt(value: Any) -> str:
    if value is None or value == "":
        return "n/a"
    if isinstance(value, float):
        return f"{value:.4f}"
    return str(value)


def evaluate(config_path: str | Path) -> dict[str, Any]:
    config = load_yaml(config_path)
    experiment = config.get("experiment", {})
    data = config.get("data", {})
    defaults = config.get("defaults", {})
    rows = _load_rows(data.get("roi_dataset_csv", "data/processed/metadata/lidc_roi_dataset.csv"), data.get("fold", 0))
    y_true = [int(row["label"]) for row in rows]
    try:
        import torch
    except Exception as exc:
        raise RuntimeError("torch is required for AUC optimization evaluation") from exc
    device_policy = defaults.get("device_policy", "auto")
    device = "cuda" if device_policy == "auto" and torch.cuda.is_available() else "cpu"
    batch_size = int(defaults.get("batch_size", 16))
    transforms = config.get("tta", {}).get("transforms", ["identity"]) if config.get("tta", {}).get("enabled", False) else ["identity"]

    member_scores = {}
    result_rows = []
    for member in config.get("members", []):
        if not Path(member["checkpoint_path"]).exists():
            result_rows.append(
                {
                    "id": member["id"],
                    "display_name": member.get("display_name", member["id"]),
                    "kind": "single",
                    "members": member["id"],
                    "auc": None,
                    "accuracy": None,
                    "sensitivity": None,
                    "specificity": None,
                    "precision": None,
                    "f1": None,
                    "confusion_matrix": None,
                    "status": "missing_checkpoint",
                }
            )
            continue
        prediction = _predict_member(member, rows, batch_size, transforms, device)
        member_scores[member["id"]] = prediction["scores"]
        result_rows.append(_row_for_result(member["id"], prediction["display_name"], y_true, prediction["scores"], "single_tta", [member["id"]]))

    for ensemble in config.get("ensembles", []):
        ids = [member_id for member_id in ensemble.get("members", []) if member_id in member_scores]
        if not ids:
            continue
        scores = np.mean(np.asarray([member_scores[member_id] for member_id in ids], dtype=np.float32), axis=0).tolist()
        result_rows.append(
            _row_for_result(
                ensemble["id"],
                ensemble.get("display_name", ensemble["id"]),
                y_true,
                scores,
                f"ensemble_{ensemble.get('method', 'mean')}_tta",
                ids,
            )
        )

    ranked = sorted(result_rows, key=lambda row: -float(row["auc"]) if row.get("auc") is not None else 999.0)
    summary = {
        "config_path": str(config_path),
        "experiment": experiment,
        "device": device,
        "fold": str(data.get("fold", 0)),
        "sample_count": len(rows),
        "tta_transforms": transforms,
        "ranked_by_auc": ranked,
        "boundary": experiment.get("boundary", ""),
    }
    output_json = experiment.get("summary_json", "artifacts/reports/auc_optimization_fold0_comparison.json")
    output_csv = experiment.get("summary_csv", "artifacts/reports/auc_optimization_fold0_comparison.csv")
    output_md = experiment.get("summary_md", "artifacts/reports/auc_optimization_fold0_comparison.md")
    write_json(output_json, summary)
    write_csv(
        output_csv,
        ranked,
        ["id", "display_name", "kind", "members", "auc", "accuracy", "sensitivity", "specificity", "precision", "f1", "confusion_matrix"],
    )
    lines = [
        "| Rank | Candidate | Kind | AUC | Accuracy | Sensitivity | Specificity | F1 | Members |",
        "| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for index, row in enumerate(ranked, start=1):
        lines.append(
            "| "
            + " | ".join(
                [
                    str(index),
                    str(row["display_name"]),
                    str(row["kind"]),
                    _fmt(row.get("auc")),
                    _fmt(row.get("accuracy")),
                    _fmt(row.get("sensitivity")),
                    _fmt(row.get("specificity")),
                    _fmt(row.get("f1")),
                    str(row.get("members", "")),
                ]
            )
            + " |"
        )
    write_markdown(
        output_md,
        "AUC Optimization Fold-0 Screen",
        {
            "Boundary": str(experiment.get("boundary", "")),
            "Device": f"device={device}\nsample_count={len(rows)}\ntta={','.join(transforms)}",
            "Results": "\n".join(lines),
        },
    )
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate TTA and soft-vote ensembles for 2.5D ROI AUC optimization.")
    parser.add_argument("--config", default="configs/experiments/auc_optimization_fold0.yml")
    args = parser.parse_args()
    summary = evaluate(args.config)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
