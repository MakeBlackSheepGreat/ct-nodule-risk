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
from src.metrics.thresholds import threshold_analysis
from src.reports.writers import write_csv, write_json, write_markdown
from src.utils.config import load_yaml


def _read_csv(path: str | Path) -> list[dict[str, Any]]:
    with Path(path).open("r", newline="", encoding="utf-8") as f:
        return [dict(row) for row in csv.DictReader(f)]


def _lidc_rows(dataset_csv: str | Path, fold: int | str) -> list[dict[str, Any]]:
    return [
        row
        for row in _read_csv(dataset_csv)
        if row.get("fold") == str(fold) and row.get("label") in {"0", "1"} and Path(row.get("input_path", "")).exists()
    ]


def _external_rows(metadata_csv: str | Path) -> list[dict[str, Any]]:
    path = Path(metadata_csv)
    if not path.exists():
        return []
    return [
        row
        for row in _read_csv(path)
        if row.get("status") == "processed"
        and row.get("label") in {"0", "1"}
        and Path(row.get("input_path", "")).exists()
        and row.get("permitted_use") == "external_labeled_frozen"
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


def _center_crop_resize(batch, crop_pct: float):
    import torch.nn.functional as F

    if crop_pct >= 0.999:
        return batch
    _, _, h, w = batch.shape
    crop_h = max(1, int(round(h * crop_pct)))
    crop_w = max(1, int(round(w * crop_pct)))
    y0 = max(0, (h - crop_h) // 2)
    x0 = max(0, (w - crop_w) // 2)
    cropped = batch[:, :, y0 : y0 + crop_h, x0 : x0 + crop_w]
    return F.interpolate(cropped, size=(h, w), mode="bilinear", align_corners=False)


def _apply_view(batch, view: dict[str, Any]):
    transformed = _center_crop_resize(batch, float(view.get("crop_pct", 1.0)))
    name = str(view.get("name", "identity"))
    if name == "identity":
        return transformed
    if name == "hflip":
        return transformed.flip(-1)
    if name == "vflip":
        return transformed.flip(-2)
    raise ValueError(f"Unsupported TTA view: {name}")


def _predict_member(member: dict[str, Any], rows: list[dict[str, Any]], views: list[dict[str, Any]], batch_size: int, device: str) -> list[float]:
    import torch

    model, channels, _ = _load_checkpoint_model(member, device)
    scores: list[float] = []
    for start in range(0, len(rows), batch_size):
        chunk = rows[start : start + batch_size]
        images = np.stack([_load_image(row["input_path"], channels) for row in chunk], axis=0)
        tensor = torch.from_numpy(images).to(device)
        view_scores = []
        with torch.no_grad():
            for view in views:
                logits = model(_apply_view(tensor, view))
                probabilities = torch.softmax(logits, dim=1)[:, 1]
                view_scores.append(probabilities.detach().cpu().numpy())
        scores.extend(np.mean(np.stack(view_scores, axis=0), axis=0).tolist())
    return scores


def _metrics_block(rows: list[dict[str, Any]], scores: list[float], threshold: float) -> dict[str, Any]:
    y_true = [int(row["label"]) for row in rows]
    metrics = binary_metrics(y_true, scores, threshold=threshold)
    return {
        "sample_count": len(rows),
        "metrics": metrics,
        "threshold_analysis": threshold_analysis(y_true, scores, selected_threshold=threshold),
    }


def _fold_metric_summary(fold_reports: list[dict[str, Any]]) -> dict[str, Any]:
    metric_names = ["auc", "accuracy", "sensitivity", "specificity", "precision", "f1"]
    summary: dict[str, Any] = {}
    completed = [report for report in fold_reports if report.get("status") == "completed"]
    for metric in metric_names:
        values = [
            float(report["metrics"][metric])
            for report in completed
            if isinstance(report.get("metrics"), dict) and report["metrics"].get(metric) is not None
        ]
        summary[metric] = {
            "mean": float(np.mean(values)) if values else None,
            "std": float(np.std(values)) if values else None,
        }
    summary["completed_fold_count"] = len(completed)
    return summary


def _select_threshold(internal_block: dict[str, Any], mode: str, fixed_threshold: float) -> float:
    if mode == "fixed":
        return fixed_threshold
    sweep = internal_block.get("threshold_analysis", {}).get("sweep", [])
    if not sweep:
        return fixed_threshold
    if mode == "best_f1":
        return float(max(sweep, key=lambda row: row.get("f1") if row.get("f1") is not None else -1.0)["threshold"])
    if mode == "youden":
        return float(
            max(
                sweep,
                key=lambda row: (row.get("sensitivity") or 0.0) + (row.get("specificity") or 0.0) - 1.0,
            )["threshold"]
        )
    if mode == "high_sensitivity":
        candidates = [row for row in sweep if (row.get("sensitivity") or 0.0) >= 0.85]
        if not candidates:
            return fixed_threshold
        return float(max(candidates, key=lambda row: row.get("specificity") or -1.0)["threshold"])
    return fixed_threshold


def _fold_member(member: dict[str, Any], fold: str) -> dict[str, Any] | None:
    if str(member.get("fold", "")) == fold:
        return member
    return None


def _evaluate_single_experiment(
    experiment: dict[str, Any],
    config: dict[str, Any],
    device: str,
) -> dict[str, Any]:
    data = config.get("data", {})
    defaults = config.get("defaults", {})
    batch_size = int(defaults.get("batch_size", 16))
    fixed_threshold = float(experiment.get("threshold", defaults.get("threshold", 0.5)))
    threshold_mode = str(experiment.get("threshold_mode", "fixed"))
    views = experiment.get("tta_views") or defaults.get("tta_views") or [{"name": "identity", "crop_pct": 1.0}]
    folds = [str(fold) for fold in data.get("folds", [0, 1, 2, 3, 4])]
    members = experiment.get("members", [])
    internal_scores: list[float] = []
    internal_rows: list[dict[str, Any]] = []
    fold_reports: list[dict[str, Any]] = []
    for fold in folds:
        rows = _lidc_rows(data["lidc_roi_dataset_csv"], fold)
        fold_scores_by_member: list[list[float]] = []
        used_member_ids: list[str] = []
        for member in members:
            fold_member = _fold_member(member, fold)
            if fold_member is None:
                continue
            if not Path(fold_member["checkpoint_path"]).exists():
                continue
            fold_scores_by_member.append(_predict_member(fold_member, rows, views, batch_size, device))
            used_member_ids.append(str(fold_member.get("id", f"fold{fold}")))
        if not fold_scores_by_member:
            fold_reports.append({"fold": fold, "status": "blocked_missing_checkpoint", "sample_count": len(rows)})
            continue
        fold_scores = np.mean(np.asarray(fold_scores_by_member, dtype=np.float32), axis=0).tolist()
        internal_scores.extend(fold_scores)
        internal_rows.extend(rows)
        fold_reports.append(
            {
                "fold": fold,
                "status": "completed",
                "sample_count": len(rows),
                "members": used_member_ids,
                "metrics": binary_metrics([int(row["label"]) for row in rows], fold_scores, threshold=fixed_threshold),
            }
        )
    if not internal_rows:
        return {
            "id": experiment["id"],
            "status": "blocked_no_internal_predictions",
            "single_factor": bool(experiment.get("single_factor", False)),
            "failure_reason": "No internal fold predictions were produced.",
        }
    initial_internal = _metrics_block(internal_rows, internal_scores, fixed_threshold)
    selected_threshold = _select_threshold(initial_internal, threshold_mode, fixed_threshold)
    internal = _metrics_block(internal_rows, internal_scores, selected_threshold)

    external_rows = _external_rows(data.get("lndb_labeled_roi_metadata_csv", ""))
    external: dict[str, Any]
    if external_rows:
        external_scores_by_member: list[list[float]] = []
        for member in experiment.get("external_members", members):
            if Path(member.get("checkpoint_path", "")).exists():
                external_scores_by_member.append(_predict_member(member, external_rows, views, batch_size, device))
        if external_scores_by_member:
            external_scores = np.mean(np.asarray(external_scores_by_member, dtype=np.float32), axis=0).tolist()
            external = _metrics_block(external_rows, external_scores, selected_threshold)
        else:
            external = {"status": "blocked_missing_external_checkpoint", "sample_count": len(external_rows)}
    else:
        external = {
            "status": "blocked_missing_lndb_labeled_roi",
            "sample_count": 0,
            "failure_reason": "Run build_lndb_manifest.py --labeled and preprocess_lndb_roi.py before external metrics.",
        }

    return {
        "id": experiment["id"],
        "display_name": experiment.get("display_name", experiment["id"]),
        "status": "completed",
        "single_factor": bool(experiment.get("single_factor", False)),
        "changed_factor": experiment.get("changed_factor", ""),
        "threshold_mode": threshold_mode,
        "selected_threshold": selected_threshold,
        "tta_views": views,
        "fold_reports": fold_reports,
        "internal_lidc_fold_summary": _fold_metric_summary(fold_reports),
        "internal_lidc": internal,
        "external_lndb": external,
        "boundary": experiment.get("boundary", ""),
    }


def _metric(report: dict[str, Any], dataset_key: str, metric: str) -> Any:
    block = report.get(dataset_key, {})
    return block.get("metrics", {}).get(metric)


def _fold_mean_metric(report: dict[str, Any], metric: str) -> Any:
    return report.get("internal_lidc_fold_summary", {}).get(metric, {}).get("mean")


def _promotion_status(report: dict[str, Any], gate: dict[str, Any]) -> tuple[bool, str]:
    if report.get("status") != "completed":
        return False, report.get("failure_reason", "not_completed")
    if not report.get("single_factor"):
        return False, "not_single_factor"
    if report.get("changed_factor") in {"", "none_baseline"}:
        return False, "baseline_reference_not_promoted"
    internal_auc = _fold_mean_metric(report, "auc")
    external_auc = _metric(report, "external_lndb", "auc")
    baseline_internal_auc = gate.get("baseline_internal_auc", gate.get("min_internal_auc", 0.8262310454877273))
    baseline_external_auc = gate.get("baseline_external_auc")
    if internal_auc is None or external_auc is None:
        return False, "missing_internal_or_external_auc"
    if float(internal_auc) < float(gate.get("min_internal_auc", 0.8262310454877273)):
        return False, "internal_auc_below_gate"
    if float(external_auc) < float(gate.get("min_external_auc", 0.0)):
        return False, "external_auc_below_gate"
    if float(internal_auc) < float(baseline_internal_auc):
        return False, "internal_auc_below_baseline"
    if baseline_external_auc is not None and float(external_auc) < float(baseline_external_auc):
        return False, "external_auc_below_baseline"
    min_external_f1 = gate.get("min_external_f1")
    external_f1 = _metric(report, "external_lndb", "f1")
    if min_external_f1 is not None and (external_f1 is None or float(external_f1) < float(min_external_f1)):
        return False, "external_f1_below_gate"
    return True, "passed"


def evaluate(config_path: str | Path) -> dict[str, Any]:
    config = load_yaml(config_path)
    try:
        import torch
    except Exception as exc:
        raise RuntimeError("torch is required for ablation evaluation") from exc
    device_policy = config.get("defaults", {}).get("device_policy", "auto")
    device = "cuda" if device_policy == "auto" and torch.cuda.is_available() else "cpu"
    if device_policy in {"cpu", "cuda"}:
        device = device_policy
    reports = [_evaluate_single_experiment(experiment, config, device) for experiment in config.get("experiments", [])]
    gate = config.get("promotion_gate", {})
    rows: list[dict[str, Any]] = []
    for report in reports:
        promoted, reason = _promotion_status(report, gate)
        rows.append(
            {
                "id": report.get("id"),
                "display_name": report.get("display_name", report.get("id")),
                "status": report.get("status"),
                "single_factor": report.get("single_factor"),
                "changed_factor": report.get("changed_factor"),
                "selected_threshold": report.get("selected_threshold"),
                "lidc_auc": _fold_mean_metric(report, "auc"),
                "lidc_accuracy": _fold_mean_metric(report, "accuracy"),
                "lidc_sensitivity": _fold_mean_metric(report, "sensitivity"),
                "lidc_specificity": _fold_mean_metric(report, "specificity"),
                "lidc_f1": _fold_mean_metric(report, "f1"),
                "lidc_pooled_auc": _metric(report, "internal_lidc", "auc"),
                "lidc_pooled_accuracy": _metric(report, "internal_lidc", "accuracy"),
                "lidc_pooled_sensitivity": _metric(report, "internal_lidc", "sensitivity"),
                "lidc_pooled_specificity": _metric(report, "internal_lidc", "specificity"),
                "lidc_pooled_f1": _metric(report, "internal_lidc", "f1"),
                "lndb_auc": _metric(report, "external_lndb", "auc"),
                "lndb_accuracy": _metric(report, "external_lndb", "accuracy"),
                "lndb_sensitivity": _metric(report, "external_lndb", "sensitivity"),
                "lndb_specificity": _metric(report, "external_lndb", "specificity"),
                "lndb_f1": _metric(report, "external_lndb", "f1"),
                "promotion_passed": promoted,
                "promotion_reason": reason,
            }
        )
    experiment_cfg = config.get("experiment", {})
    summary = {
        "config_path": str(config_path),
        "experiment": experiment_cfg,
        "device": device,
        "reports": reports,
        "summary_rows": rows,
        "promotion_gate": gate,
        "boundary": experiment_cfg.get("boundary", ""),
    }
    output_json = experiment_cfg.get("summary_json", "artifacts/reports/convnext_small_ablation_lidc_lndb_summary.json")
    output_md = experiment_cfg.get("summary_md", "artifacts/reports/convnext_small_ablation_lidc_lndb_summary.md")
    output_csv = experiment_cfg.get("summary_csv", "artifacts/reports/convnext_small_ablation_lidc_lndb_summary.csv")
    write_json(output_json, summary)
    write_csv(output_csv, rows, list(rows[0].keys()) if rows else ["id"])
    table = [
        "| ID | Factor | LIDC AUC | LDNb AUC | LDNb F1 | Promotion | Reason |",
        "| --- | --- | ---: | ---: | ---: | --- | --- |",
    ]
    for row in rows:
        table.append(
            "| {id} | {factor} | {lidc_auc} | {lndb_auc} | {lndb_f1} | {promotion} | {reason} |".format(
                id=row["id"],
                factor=row["changed_factor"],
                lidc_auc=_fmt(row["lidc_auc"]),
                lndb_auc=_fmt(row["lndb_auc"]),
                lndb_f1=_fmt(row["lndb_f1"]),
                promotion=row["promotion_passed"],
                reason=row["promotion_reason"],
            )
        )
    write_markdown(
        output_md,
        "ConvNeXt-Small 2.5D LIDC/LDNb Ablation Summary",
        {
            "Boundary": str(experiment_cfg.get("boundary", "")),
            "Device": f"device={device}",
            "Results": "\n".join(table),
        },
    )
    return summary


def _fmt(value: Any) -> str:
    if value is None or value == "":
        return "n/a"
    if isinstance(value, float):
        return f"{value:.4f}"
    return str(value)


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate single-factor 2.5D ConvNeXt-Small ablations on LIDC and LNDb.")
    parser.add_argument("--config", default="configs/experiments/convnext_small_ablation_lidc_lndb.yml")
    args = parser.parse_args()
    summary = evaluate(args.config)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
