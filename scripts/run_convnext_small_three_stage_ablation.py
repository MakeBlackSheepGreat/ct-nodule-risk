from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.evaluate_convnext_small_ablation_lidc_lndb import (  # noqa: E402
    _external_rows,
    _lidc_rows,
    _metrics_block,
    _predict_member,
)
from src.metrics.calibration import apply_calibration, calibration_metrics, fit_platt  # noqa: E402
from src.metrics.classification import binary_metrics  # noqa: E402
from src.metrics.thresholds import threshold_sweep  # noqa: E402
from src.models.roi_classifier_training import train_roi_classifier  # noqa: E402
from src.reports.writers import write_csv, write_json, write_markdown  # noqa: E402
from src.utils.config import load_yaml  # noqa: E402


def _read_json(path: str | Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _write_temp_config(base_config: str | Path, config: dict[str, Any], output_path: str | Path) -> Path:
    import yaml

    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = load_yaml(base_config)
    payload.setdefault("training", {}).update(config)
    path.write_text(yaml.safe_dump(payload, sort_keys=False, allow_unicode=True), encoding="utf-8")
    return path


def _fmt(value: Any) -> str:
    if value is None or value == "":
        return "n/a"
    if isinstance(value, float):
        return f"{value:.4f}"
    return str(value)


def _metric(block: dict[str, Any], name: str) -> Any:
    return block.get("metrics", {}).get(name)


def _candidate_threshold(y_true: list[int], scores: list[float], mode: str, fixed: float) -> float:
    if mode == "fixed":
        return fixed
    sweep = threshold_sweep(y_true, scores)
    if mode == "youden":
        return float(max(sweep, key=lambda row: (row.get("sensitivity") or 0.0) + (row.get("specificity") or 0.0) - 1.0)["threshold"])
    if mode == "high_sensitivity":
        candidates = [row for row in sweep if (row.get("sensitivity") or 0.0) >= 0.85]
        if not candidates:
            return fixed
        return float(max(candidates, key=lambda row: row.get("specificity") or -1.0)["threshold"])
    raise ValueError(f"Unsupported threshold mode: {mode}")


def _promotion(candidate: dict[str, Any], baseline: dict[str, Any], stage: str) -> tuple[bool, str]:
    c_lidc_auc = _metric(candidate["internal_lidc"], "auc")
    b_lidc_auc = _metric(baseline["internal_lidc"], "auc")
    c_lndb_auc = _metric(candidate["external_lndb"], "auc")
    b_lndb_auc = _metric(baseline["external_lndb"], "auc")
    c_lndb_f1 = _metric(candidate["external_lndb"], "f1")
    b_lndb_f1 = _metric(baseline["external_lndb"], "f1")
    c_sens = _metric(candidate["external_lndb"], "sensitivity")
    b_sens = _metric(baseline["external_lndb"], "sensitivity")
    c_spec = _metric(candidate["external_lndb"], "specificity")
    b_spec = _metric(baseline["external_lndb"], "specificity")
    if c_lidc_auc is None or c_lndb_auc is None:
        return False, "missing_auc"
    if float(c_lidc_auc) < float(b_lidc_auc):
        return False, "lidc_auc_below_stage_baseline"
    if float(c_lndb_auc) < float(b_lndb_auc):
        return False, "lndb_auc_below_stage_baseline"
    if c_lndb_f1 is not None and b_lndb_f1 is not None and float(c_lndb_f1) < float(b_lndb_f1):
        return False, "lndb_f1_below_stage_baseline"
    if c_sens is not None and b_sens is not None and float(c_sens) < float(b_sens) - 0.03:
        return False, "lndb_sensitivity_drop_gt_0p03"
    if c_spec is not None and b_spec is not None and float(c_spec) < float(b_spec) - 0.03:
        return False, "lndb_specificity_drop_gt_0p03"
    if stage == "threshold_calibration":
        c_cal = candidate.get("internal_calibration", {})
        b_cal = baseline.get("internal_calibration", {})
        brier_ok = c_cal.get("brier") is not None and b_cal.get("brier") is not None and c_cal["brier"] <= b_cal["brier"]
        nll_ok = c_cal.get("nll") is not None and b_cal.get("nll") is not None and c_cal["nll"] <= b_cal["nll"]
        if not (brier_ok or nll_ok):
            return False, "calibration_metric_not_improved"
    return True, "passed"


def _members_from_runtime(runtime: dict[str, Any]) -> list[dict[str, Any]]:
    return list(runtime.get("model_members") or runtime.get("members") or [])


def _evaluate_checkpoint_set(
    *,
    name: str,
    members: list[dict[str, Any]],
    data_cfg: dict[str, Any],
    defaults: dict[str, Any],
    threshold: float,
    calibration: dict[str, Any] | None = None,
) -> dict[str, Any]:
    import torch

    device_policy = defaults.get("device_policy", "auto")
    device = "cuda" if device_policy == "auto" and torch.cuda.is_available() else "cpu"
    if device_policy in {"cpu", "cuda"}:
        device = device_policy
    views = defaults.get("tta_views") or [{"name": "identity", "crop_pct": 1.0}]
    batch_size = int(defaults.get("batch_size", 16))
    internal_rows: list[dict[str, Any]] = []
    internal_scores: list[float] = []
    fold_reports: list[dict[str, Any]] = []
    for fold in [str(item) for item in data_cfg.get("folds", [0, 1, 2, 3, 4])]:
        rows = _lidc_rows(data_cfg["lidc_roi_dataset_csv"], fold)
        fold_member = next((member for member in members if str(member.get("fold", "")) == fold), None)
        if fold_member is None or not Path(fold_member.get("checkpoint_path", "")).exists():
            fold_reports.append({"fold": fold, "status": "blocked_missing_checkpoint", "sample_count": len(rows)})
            continue
        scores = _predict_member(fold_member, rows, views, batch_size, device)
        scores = apply_calibration(scores, calibration)
        internal_rows.extend(rows)
        internal_scores.extend(scores)
        fold_reports.append(
            {
                "fold": fold,
                "status": "completed",
                "sample_count": len(rows),
                "metrics": binary_metrics([int(row["label"]) for row in rows], scores, threshold=threshold),
                "checkpoint_path": fold_member.get("checkpoint_path", ""),
            }
        )
    external_rows = _external_rows(data_cfg.get("lndb_labeled_roi_metadata_csv", ""))
    external_scores_by_member = []
    for member in members:
        if Path(member.get("checkpoint_path", "")).exists():
            external_scores_by_member.append(_predict_member(member, external_rows, views, batch_size, device))
    external_scores = np.mean(np.asarray(external_scores_by_member, dtype=np.float32), axis=0).tolist() if external_scores_by_member else []
    external_scores = apply_calibration(external_scores, calibration)
    y_internal = [int(row["label"]) for row in internal_rows]
    y_external = [int(row["label"]) for row in external_rows]
    return {
        "id": name,
        "status": "completed" if internal_rows and external_rows else "blocked_missing_predictions",
        "threshold": threshold,
        "calibration": calibration or {"method": "identity"},
        "fold_reports": fold_reports,
        "internal_lidc": _metrics_block(internal_rows, internal_scores, threshold),
        "external_lndb": _metrics_block(external_rows, external_scores, threshold),
        "internal_calibration": calibration_metrics(y_internal, internal_scores) if y_internal else {},
        "external_calibration": calibration_metrics(y_external, external_scores) if y_external else {},
        "members": members,
    }


def _run_threshold_calibration(config: dict[str, Any], current_runtime: dict[str, Any]) -> dict[str, Any]:
    data_cfg = config["data"]
    defaults = config["defaults"]
    members = _members_from_runtime(current_runtime)
    base_threshold = float(current_runtime.get("threshold", 0.5))
    baseline = _evaluate_checkpoint_set(
        name="threshold_baseline_fixed_0p5",
        members=members,
        data_cfg=data_cfg,
        defaults=defaults,
        threshold=base_threshold,
    )
    y_internal = [int(row["label"]) for row in _collect_internal_rows(data_cfg)]
    raw_internal_scores = _collect_internal_scores(members, data_cfg, defaults)
    platt = fit_platt(y_internal, raw_internal_scores)
    candidates = []
    for calibration in [{"method": "identity"}, platt]:
        calibrated_scores = apply_calibration(raw_internal_scores, calibration)
        for mode in ["fixed", "youden", "high_sensitivity"]:
            threshold = _candidate_threshold(y_internal, calibrated_scores, mode, base_threshold)
            candidate = _evaluate_checkpoint_set(
                name=f"{calibration.get('method', 'identity')}_{mode}",
                members=members,
                data_cfg=data_cfg,
                defaults=defaults,
                threshold=threshold,
                calibration=calibration,
            )
            candidate["changed_factor"] = "threshold_calibration_only"
            candidate["threshold_mode"] = mode
            candidate["promotion_passed"], candidate["promotion_reason"] = _promotion(candidate, baseline, "threshold_calibration")
            candidates.append(candidate)
    best = _best_candidate(candidates, baseline)
    return {"stage": "threshold_calibration", "baseline": baseline, "candidates": candidates, "best": best}


def _collect_internal_rows(data_cfg: dict[str, Any]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for fold in data_cfg.get("folds", [0, 1, 2, 3, 4]):
        rows.extend(_lidc_rows(data_cfg["lidc_roi_dataset_csv"], fold))
    return rows


def _collect_internal_scores(members: list[dict[str, Any]], data_cfg: dict[str, Any], defaults: dict[str, Any]) -> list[float]:
    import torch

    device_policy = defaults.get("device_policy", "auto")
    device = "cuda" if device_policy == "auto" and torch.cuda.is_available() else "cpu"
    if device_policy in {"cpu", "cuda"}:
        device = device_policy
    scores: list[float] = []
    for fold in [str(item) for item in data_cfg.get("folds", [0, 1, 2, 3, 4])]:
        rows = _lidc_rows(data_cfg["lidc_roi_dataset_csv"], fold)
        fold_member = next(member for member in members if str(member.get("fold", "")) == fold)
        scores.extend(
            _predict_member(
                fold_member,
                rows,
                defaults.get("tta_views") or [{"name": "identity", "crop_pct": 1.0}],
                int(defaults.get("batch_size", 16)),
                device,
            )
        )
    return scores


def _best_candidate(candidates: list[dict[str, Any]], baseline: dict[str, Any]) -> dict[str, Any]:
    promoted = [candidate for candidate in candidates if candidate.get("promotion_passed")]
    if not promoted:
        return {"status": "rejected_all", "baseline": baseline["id"]}
    return max(
        promoted,
        key=lambda item: (
            _metric(item["external_lndb"], "auc") or -1.0,
            _metric(item["external_lndb"], "f1") or -1.0,
            _metric(item["internal_lidc"], "auc") or -1.0,
        ),
    )


def _stage_output_path(config: dict[str, Any], stage_name: str) -> Path:
    return Path(config["experiment"]["output_dir"]) / f"{stage_name}_summary.json"


def _load_stage_report(config: dict[str, Any], stage_name: str) -> dict[str, Any] | None:
    output = _stage_output_path(config, stage_name)
    if output.exists():
        return _read_json(output)
    return None


def _write_stage_report(config: dict[str, Any], stage: dict[str, Any]) -> None:
    output = _stage_output_path(config, stage["stage"])
    rows = _summary_rows([stage])
    write_json(output, stage)
    write_csv(output.with_suffix(".csv"), rows, list(rows[0].keys()) if rows else ["stage", "id"])
    table = [
        "| ID | LIDC AUC | LDNb AUC | LDNb F1 | Promotion | Reason |",
        "| --- | ---: | ---: | ---: | --- | --- |",
    ]
    for row in rows:
        table.append(
            f"| {row['id']} | {_fmt(row['lidc_auc'])} | {_fmt(row['lndb_auc'])} | {_fmt(row['lndb_f1'])} | {row['promotion_passed']} | {row['promotion_reason']} |"
        )
    write_markdown(
        output.with_suffix(".md"),
        f"{stage['stage']} Summary",
        {
            "Best": str(stage.get("best", {}).get("id", stage.get("best", {}).get("status", "n/a"))),
            "Results": "\n".join(table),
        },
    )


def _train_5fold_variant(config: dict[str, Any], variant: dict[str, Any], stage_name: str) -> list[dict[str, Any]]:
    experiment = config["experiment"]
    base_config = experiment["base_train_config"]
    output_dir = Path(experiment["output_dir"]) / stage_name / variant["id"]
    output_dir.mkdir(parents=True, exist_ok=True)
    reports = []
    for fold in config["data"].get("folds", [0, 1, 2, 3, 4]):
        train_overrides = copy.deepcopy(config.get("_base_training_context", {}))
        train_overrides.update(copy.deepcopy(variant.get("training", {})))
        train_overrides["fold"] = int(fold)
        temp_config = _write_temp_config(base_config, train_overrides, output_dir / f"config_fold{fold}.yml")
        report_path = output_dir / f"{variant['id']}_fold{fold}.json"
        if report_path.exists() and bool(config.get("training", {}).get("skip_existing", True)):
            report = _read_json(report_path)
        else:
            report = train_roi_classifier(temp_config, report_path)
        reports.append(report)
    return reports


def _is_reference_variant(variant: dict[str, Any]) -> bool:
    variant_id = str(variant.get("id", ""))
    return variant_id.endswith("_reference") or "_baseline" in variant_id or variant.get("reference", False)


def _members_from_reports(reports: list[dict[str, Any]], timm_name: str) -> list[dict[str, Any]]:
    return [
        {
            "id": f"{Path(report['checkpoint_path']).stem}",
            "fold": int(report["fold"]),
            "timm_name": timm_name,
            "checkpoint_path": report["checkpoint_path"],
            "channels": 5,
        }
        for report in reports
    ]


def _run_training_stage(
    config: dict[str, Any],
    current_runtime: dict[str, Any],
    stage_name: str,
    variants_key: str,
) -> dict[str, Any]:
    data_cfg = config["data"]
    defaults = config["defaults"]
    baseline_members = _members_from_runtime(current_runtime)
    baseline = _evaluate_checkpoint_set(
        name=f"{stage_name}_baseline_current_runtime",
        members=baseline_members,
        data_cfg=data_cfg,
        defaults=defaults,
        threshold=float(current_runtime.get("threshold", 0.5)),
        calibration=current_runtime.get("calibration"),
    )
    candidates = []
    for variant in config.get(variants_key, []):
        stage_config = copy.deepcopy(config)
        if stage_name == "training_schedule":
            stage_config["_base_training_context"] = copy.deepcopy(
                current_runtime.get("training_context", {}).get("training", {})
            )
        reports = _train_5fold_variant(stage_config if stage_name == "training_schedule" else config, variant, stage_name)
        members = _members_from_reports(reports, config["model"]["timm_name"])
        candidate = _evaluate_checkpoint_set(
            name=variant["id"],
            members=members,
            data_cfg=data_cfg,
            defaults=defaults,
            threshold=float(current_runtime.get("threshold", 0.5)),
            calibration=current_runtime.get("calibration"),
        )
        candidate["changed_factor"] = stage_name
        candidate["training_variant"] = variant
        candidate["training_reports"] = [report.get("config_path", "") for report in reports]
        if _is_reference_variant(variant):
            candidate["promotion_passed"], candidate["promotion_reason"] = False, "baseline_reference_not_promoted"
        else:
            candidate["promotion_passed"], candidate["promotion_reason"] = _promotion(candidate, baseline, stage_name)
        candidates.append(candidate)
        partial_stage = {"stage": stage_name, "baseline": baseline, "candidates": candidates, "best": _best_candidate(candidates, baseline)}
        _write_stage_report(config, partial_stage)
    best = _best_candidate(candidates, baseline)
    return {"stage": stage_name, "baseline": baseline, "candidates": candidates, "best": best}


def _runtime_from_stage(current_runtime: dict[str, Any], stage: dict[str, Any], version_suffix: str) -> dict[str, Any]:
    best = stage.get("best", {})
    if best.get("status") == "rejected_all":
        return current_runtime
    runtime = copy.deepcopy(current_runtime)
    runtime["model_version"] = f"roi-2p5d-convnext-small-5fold-tta-{version_suffix}"
    runtime["threshold"] = float(best.get("threshold", runtime.get("threshold", 0.5)))
    runtime["threshold_source"] = f"{stage['stage']}:{best.get('id')}"
    calibration = best.get("calibration")
    if calibration and calibration.get("method") != "identity":
        runtime["calibration"] = calibration
    if best.get("members"):
        runtime["model_members"] = best["members"]
    if best.get("training_variant"):
        runtime["training_context"] = {
            "stage": stage["stage"],
            "variant_id": best.get("training_variant", {}).get("id"),
            "training": copy.deepcopy(best.get("training_variant", {}).get("training", {})),
        }
    return runtime


def _summary_rows(stages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    for stage in stages:
        for candidate in stage.get("candidates", []):
            rows.append(
                {
                    "stage": stage["stage"],
                    "id": candidate["id"],
                    "lidc_auc": _metric(candidate["internal_lidc"], "auc"),
                    "lidc_f1": _metric(candidate["internal_lidc"], "f1"),
                    "lndb_auc": _metric(candidate["external_lndb"], "auc"),
                    "lndb_f1": _metric(candidate["external_lndb"], "f1"),
                    "lndb_sensitivity": _metric(candidate["external_lndb"], "sensitivity"),
                    "lndb_specificity": _metric(candidate["external_lndb"], "specificity"),
                    "threshold": candidate.get("threshold"),
                    "calibration": candidate.get("calibration", {}).get("method"),
                    "promotion_passed": candidate.get("promotion_passed"),
                    "promotion_reason": candidate.get("promotion_reason"),
                }
            )
    return rows


def _write_final_summary(config: dict[str, Any], stages: list[dict[str, Any]], current_runtime: dict[str, Any], config_path: str | Path) -> dict[str, Any]:
    rows = _summary_rows(stages)
    summary = {
        "config_path": str(config_path),
        "stages": stages,
        "summary_rows": rows,
        "promoted_runtime": current_runtime,
        "boundary": config["experiment"].get("boundary", ""),
    }
    outputs = config["experiment"]
    write_json(outputs["summary_json"], summary)
    write_csv(outputs["summary_csv"], rows, list(rows[0].keys()) if rows else ["stage", "id"])
    table = [
        "| Stage | ID | LIDC AUC | LDNb AUC | LDNb F1 | Promotion | Reason |",
        "| --- | --- | ---: | ---: | ---: | --- | --- |",
    ]
    for row in rows:
        table.append(
            f"| {row['stage']} | {row['id']} | {_fmt(row['lidc_auc'])} | {_fmt(row['lndb_auc'])} | {_fmt(row['lndb_f1'])} | {row['promotion_passed']} | {row['promotion_reason']} |"
        )
    write_markdown(
        outputs["summary_md"],
        "ConvNeXt-Small Three-Stage Ablation",
        {
            "Boundary": config["experiment"].get("boundary", ""),
            "Results": "\n".join(table),
            "Promoted Runtime": f"```json\n{json.dumps(current_runtime, ensure_ascii=False, indent=2)}\n```",
        },
    )
    return summary


STAGE_ORDER = ["threshold_calibration", "light_augmentation", "training_schedule"]


def _stage_index(stage_name: str | None) -> int:
    if stage_name is None:
        return 0
    return STAGE_ORDER.index(stage_name)


def _should_run_stage(stage_name: str, start_stage: str | None, stage_only: str | None) -> bool:
    if stage_only is not None:
        return stage_name == stage_only
    return STAGE_ORDER.index(stage_name) >= _stage_index(start_stage)


def _restore_prior_stage(
    *,
    config: dict[str, Any],
    stages: list[dict[str, Any]],
    current_runtime: dict[str, Any],
    stage_name: str,
    version_suffix: str,
) -> dict[str, Any]:
    stage = _load_stage_report(config, stage_name)
    if stage is None:
        raise FileNotFoundError(
            f"Cannot start after {stage_name!r}: missing prior report {_stage_output_path(config, stage_name)}"
        )
    stages.append(stage)
    return _runtime_from_stage(current_runtime, stage, version_suffix)


def run(
    config_path: str | Path,
    stop_after_stage: str | None = None,
    start_stage: str | None = None,
    stage_only: str | None = None,
) -> dict[str, Any]:
    config = load_yaml(config_path)
    runtime_config = load_yaml(config["experiment"]["runtime_config"])
    current_runtime = runtime_config["runtime"]
    stages = []
    if _should_run_stage("threshold_calibration", start_stage, stage_only):
        threshold_stage = _run_threshold_calibration(config, current_runtime)
        stages.append(threshold_stage)
        _write_stage_report(config, threshold_stage)
    else:
        threshold_stage = _load_stage_report(config, "threshold_calibration")
        if threshold_stage is not None:
            stages.append(threshold_stage)
    if threshold_stage is not None:
        current_runtime = _runtime_from_stage(current_runtime, threshold_stage, "mainline-v3")
    elif start_stage in {"light_augmentation", "training_schedule"} or stage_only in {"light_augmentation", "training_schedule"}:
        current_runtime = _restore_prior_stage(
            config=config,
            stages=stages,
            current_runtime=current_runtime,
            stage_name="threshold_calibration",
            version_suffix="mainline-v3",
        )
    if stop_after_stage == "threshold_calibration" or stage_only == "threshold_calibration":
        return _write_final_summary(config, stages, current_runtime, config_path)

    if _should_run_stage("light_augmentation", start_stage, stage_only):
        augmentation_stage = _run_training_stage(config, current_runtime, "light_augmentation", "augmentation_variants")
        stages.append(augmentation_stage)
        _write_stage_report(config, augmentation_stage)
    else:
        augmentation_stage = _load_stage_report(config, "light_augmentation")
        if augmentation_stage is not None:
            stages.append(augmentation_stage)
    if augmentation_stage is not None:
        current_runtime = _runtime_from_stage(current_runtime, augmentation_stage, "mainline-v4")
    elif start_stage == "training_schedule" or stage_only == "training_schedule":
        current_runtime = _restore_prior_stage(
            config=config,
            stages=stages,
            current_runtime=current_runtime,
            stage_name="light_augmentation",
            version_suffix="mainline-v4",
        )
    if stop_after_stage == "light_augmentation" or stage_only == "light_augmentation":
        return _write_final_summary(config, stages, current_runtime, config_path)

    if _should_run_stage("training_schedule", start_stage, stage_only):
        schedule_stage = _run_training_stage(config, current_runtime, "training_schedule", "schedule_variants")
        stages.append(schedule_stage)
        _write_stage_report(config, schedule_stage)
        current_runtime = _runtime_from_stage(current_runtime, schedule_stage, "mainline-v5")
    return _write_final_summary(config, stages, current_runtime, config_path)


def main() -> int:
    parser = argparse.ArgumentParser(description="Run threshold/calibration, augmentation, and schedule ablations for ConvNeXt-Small.")
    parser.add_argument("--config", default="configs/experiments/convnext_small_three_stage_ablation.yml")
    parser.add_argument("--stop-after-stage", choices=["threshold_calibration", "light_augmentation", "training_schedule"], default=None)
    parser.add_argument("--start-stage", choices=["threshold_calibration", "light_augmentation", "training_schedule"], default=None)
    parser.add_argument("--stage-only", choices=["threshold_calibration", "light_augmentation", "training_schedule"], default=None)
    args = parser.parse_args()
    summary = run(args.config, stop_after_stage=args.stop_after_stage, start_stage=args.start_stage, stage_only=args.stage_only)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
