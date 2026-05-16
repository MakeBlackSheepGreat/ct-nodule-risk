from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.evaluate_convnext_small_ablation_lidc_lndb import (  # noqa: E402
    _external_rows,
    _lidc_rows,
    _metrics_block,
    _predict_member,
)
from src.models.roi_classifier_training import train_roi_classifier  # noqa: E402
from src.reports.writers import write_csv, write_json, write_markdown  # noqa: E402
from src.utils.config import load_yaml  # noqa: E402


def _read_json(path: str | Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _load_or_train(config_path: str | Path, report_path: str | Path, skip_existing: bool) -> dict[str, Any]:
    path = Path(report_path)
    if skip_existing and path.exists():
        return _read_json(path)
    return train_roi_classifier(config_path, path, overrides={"training": {"fold": 0}})


def _member_from_report(report: dict[str, Any], *, member_id: str, channels: int) -> dict[str, Any]:
    return {
        "id": member_id,
        "fold": int(report.get("fold", 0)),
        "timm_name": report.get("timm_model_name", "convnext_small.fb_in1k"),
        "checkpoint_path": report["checkpoint_path"],
        "channels": channels,
    }


def _predict_rows(
    *,
    member: dict[str, Any],
    rows: list[dict[str, Any]],
    views: list[dict[str, Any]],
    batch_size: int,
    device: str,
    threshold: float,
) -> dict[str, Any]:
    if not rows:
        return {"status": "blocked_no_rows", "sample_count": 0}
    scores = _predict_member(member, rows, views, batch_size, device)
    return {
        "status": "completed",
        "member_id": member["id"],
        "checkpoint_path": member["checkpoint_path"],
        **_metrics_block(rows, scores, threshold),
    }


def _metric(block: dict[str, Any], key: str) -> float | None:
    value = block.get("metrics", {}).get(key) if isinstance(block, dict) else None
    return None if value is None else float(value)


def _delta(candidate: dict[str, Any], baseline: dict[str, Any], key: str) -> float | None:
    left = _metric(candidate, key)
    right = _metric(baseline, key)
    if left is None or right is None:
        return None
    return left - right


def _format(value: Any) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, float):
        return f"{value:.4f}"
    return str(value)


def _summary_rows(results: dict[str, Any]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for model_key in ["baseline_5ch", "segmask_6ch"]:
        model = results[model_key]
        for mode_name, mode in model["evaluation"].items():
            for dataset_key in ["internal_lidc_fold0", "external_lndb_labeled"]:
                block = mode[dataset_key]
                metrics = block.get("metrics", {})
                rows.append(
                    {
                        "model": model_key,
                        "mode": mode_name,
                        "dataset": dataset_key,
                        "sample_count": block.get("sample_count"),
                        "auc": metrics.get("auc"),
                        "accuracy": metrics.get("accuracy"),
                        "sensitivity": metrics.get("sensitivity"),
                        "specificity": metrics.get("specificity"),
                        "precision": metrics.get("precision"),
                        "f1": metrics.get("f1"),
                        "checkpoint_path": model["member"]["checkpoint_path"],
                    }
                )
    return rows


def run(args: argparse.Namespace) -> dict[str, Any]:
    try:
        import torch
    except Exception as exc:
        raise RuntimeError("torch is required for segmentation-mask classification ablation") from exc

    runtime = load_yaml(args.runtime_config).get("runtime", {})
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if args.device in {"cpu", "cuda"}:
        device = args.device
    threshold = float(args.threshold if args.threshold is not None else runtime.get("threshold", 0.5))
    tta_views = runtime.get("tta_views") or [{"name": "identity", "crop_pct": 1.0}]
    eval_modes = {
        "identity": [{"name": "identity", "crop_pct": 1.0}],
        "runtime_tta": tta_views,
    }

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    baseline_report = _load_or_train(
        args.baseline_config,
        output_dir / "convnext_small_from3d_fold0.json",
        skip_existing=args.skip_existing,
    )
    segmask_report = _load_or_train(
        args.segmask_config,
        output_dir / "convnext_small_segmask_fold0.json",
        skip_existing=args.skip_existing,
    )
    baseline_member = _member_from_report(baseline_report, member_id="convnext_small_from3d_fold0", channels=5)
    segmask_member = _member_from_report(segmask_report, member_id="convnext_small_segmask_fold0", channels=6)
    baseline_internal_rows = _lidc_rows(args.lidc_baseline_csv, fold=0)
    segmask_internal_rows = _lidc_rows(args.lidc_segmask_csv, fold=0)
    baseline_external_rows = _external_rows(args.lndb_baseline_csv)
    segmask_external_rows = _external_rows(args.lndb_segmask_csv)

    def evaluate_member(member: dict[str, Any], internal_rows: list[dict[str, Any]], external_rows: list[dict[str, Any]]) -> dict[str, Any]:
        evaluation: dict[str, Any] = {}
        for mode_name, views in eval_modes.items():
            evaluation[mode_name] = {
                "views": views,
                "internal_lidc_fold0": _predict_rows(
                    member=member,
                    rows=internal_rows,
                    views=views,
                    batch_size=int(args.batch_size),
                    device=device,
                    threshold=threshold,
                ),
                "external_lndb_labeled": _predict_rows(
                    member=member,
                    rows=external_rows,
                    views=views,
                    batch_size=int(args.batch_size),
                    device=device,
                    threshold=threshold,
                ),
            }
        return evaluation

    baseline = {
        "training_report": baseline_report,
        "member": baseline_member,
        "evaluation": evaluate_member(baseline_member, baseline_internal_rows, baseline_external_rows),
    }
    segmask = {
        "training_report": segmask_report,
        "member": segmask_member,
        "evaluation": evaluate_member(segmask_member, segmask_internal_rows, segmask_external_rows),
    }
    deltas: dict[str, Any] = {}
    for mode_name in eval_modes:
        deltas[mode_name] = {
            "internal_lidc_fold0": {
                metric: _delta(
                    segmask["evaluation"][mode_name]["internal_lidc_fold0"],
                    baseline["evaluation"][mode_name]["internal_lidc_fold0"],
                    metric,
                )
                for metric in ["auc", "accuracy", "sensitivity", "specificity", "precision", "f1"]
            },
            "external_lndb_labeled": {
                metric: _delta(
                    segmask["evaluation"][mode_name]["external_lndb_labeled"],
                    baseline["evaluation"][mode_name]["external_lndb_labeled"],
                    metric,
                )
                for metric in ["auc", "accuracy", "sensitivity", "specificity", "precision", "f1"]
            },
        }
    primary_delta = deltas["runtime_tta"]
    internal_auc_delta = primary_delta["internal_lidc_fold0"]["auc"]
    external_auc_delta = primary_delta["external_lndb_labeled"]["auc"]
    external_f1_delta = primary_delta["external_lndb_labeled"]["f1"]
    if internal_auc_delta is not None and external_auc_delta is not None and internal_auc_delta >= 0 and external_auc_delta >= 0:
        decision = "candidate_pending_5fold"
        reason = "fold0_internal_and_lndb_auc_not_lower; full 5-fold mask-channel training required before promotion"
        if external_f1_delta is not None and external_f1_delta < 0:
            decision = "candidate_not_promoted"
            reason = "external_f1_dropped_despite_auc_not_lower"
    else:
        decision = "rejected_not_promoted"
        reason = "segmentation_mask_channel_did_not_improve_fold0_internal_and_external_auc"
    current_mainline_external = _read_json(args.current_mainline_external_report) if Path(args.current_mainline_external_report).exists() else {}
    report = {
        "status": "completed",
        "device": device,
        "threshold": threshold,
        "runtime_config": args.runtime_config,
        "single_factor": "classification input channel only: 5 CT slices vs 5 CT slices plus ROI mask channel",
        "baseline_5ch": baseline,
        "segmask_6ch": segmask,
        "deltas_segmask_minus_baseline": deltas,
        "promotion_decision": {
            "status": decision,
            "reason": reason,
            "runtime_updated": False,
        },
        "current_mainline_external_reference": {
            "report_path": args.current_mainline_external_report,
            "model_version": current_mainline_external.get("model_version"),
            "metrics": current_mainline_external.get("metrics", {}),
            "note": "The current mainline is a 5-fold 5-channel ensemble and is not directly comparable to the fold0-only mask-channel ablation.",
        },
        "boundary": (
            "This ablation tests whether an ROI mask channel helps classification. It does not validate full-CT detection, "
            "and LDNb labeled ROI is external-style frozen validation only."
        ),
    }
    output_json = output_dir / "segmask_ablation_fold0_summary.json"
    output_csv = output_dir / "segmask_ablation_fold0_summary.csv"
    output_md = output_dir / "segmask_ablation_fold0_summary.md"
    rows = _summary_rows(report)
    write_json(output_json, report)
    write_csv(
        output_csv,
        rows,
        ["model", "mode", "dataset", "sample_count", "auc", "accuracy", "sensitivity", "specificity", "precision", "f1", "checkpoint_path"],
    )
    table = [
        "| Model | Mode | Dataset | AUC | Acc | Sens | Spec | F1 |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in rows:
        table.append(
            "| "
            + " | ".join(
                [
                    row["model"],
                    row["mode"],
                    row["dataset"],
                    _format(row["auc"]),
                    _format(row["accuracy"]),
                    _format(row["sensitivity"]),
                    _format(row["specificity"]),
                    _format(row["f1"]),
                ]
            )
            + " |"
        )
    delta_table = [
        "| Mode | Dataset | dAUC | dAcc | dSens | dSpec | dF1 |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for mode_name, mode_delta in deltas.items():
        for dataset_name, values in mode_delta.items():
            delta_table.append(
                "| "
                + " | ".join(
                    [
                        mode_name,
                        dataset_name,
                        _format(values["auc"]),
                        _format(values["accuracy"]),
                        _format(values["sensitivity"]),
                        _format(values["specificity"]),
                        _format(values["f1"]),
                    ]
                )
                + " |"
            )
    write_markdown(
        output_md,
        "Segmentation-Mask Classification Ablation",
        {
            "Boundary": report["boundary"],
            "Results": "\n".join(table),
            "Delta Segmask Minus Baseline": "\n".join(delta_table),
            "Promotion Decision": json.dumps(report["promotion_decision"], ensure_ascii=False, indent=2),
            "Current Mainline External Reference": json.dumps(report["current_mainline_external_reference"], ensure_ascii=False, indent=2),
        },
    )
    print(json.dumps({"summary_json": str(output_json), "decision": report["promotion_decision"]}, ensure_ascii=False, indent=2))
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="Train and evaluate fold0 ConvNeXt-Small with and without an ROI segmentation mask channel.")
    parser.add_argument("--baseline-config", default="configs/train/roi_2p5d_convnext_small_from_3d.yml")
    parser.add_argument("--segmask-config", default="configs/train/roi_2p5d_convnext_small_segmask.yml")
    parser.add_argument("--lidc-baseline-csv", default="data/processed/metadata/lidc_roi_2p5d_from_3d_dataset.csv")
    parser.add_argument("--lidc-segmask-csv", default="data/processed/metadata/lidc_roi_2p5d_segmask_dataset.csv")
    parser.add_argument("--lndb-baseline-csv", default="data/processed/metadata/lndb_labeled_roi_preprocessed.csv")
    parser.add_argument("--lndb-segmask-csv", default="data/processed/metadata/lndb_labeled_roi_segmask_preprocessed.csv")
    parser.add_argument("--runtime-config", default="configs/inference/demo.yml")
    parser.add_argument("--current-mainline-external-report", default="artifacts/reports/lndb_labeled_benchmark_v6.json")
    parser.add_argument("--output-dir", default="artifacts/reports/segmask_classification")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--threshold", type=float, default=None)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--skip-existing", action=argparse.BooleanOptionalAction, default=True)
    args = parser.parse_args()
    report = run(args)
    return 0 if report["status"] == "completed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
