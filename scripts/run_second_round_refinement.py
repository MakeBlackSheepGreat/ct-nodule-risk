from __future__ import annotations

import argparse
import copy
import csv
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.evaluate_convnext_small_ablation_lidc_lndb import (  # noqa: E402
    _metrics_block,
)
from scripts.run_mainline_four_point_optimization import (  # noqa: E402
    _load_image,
    _members_from_runtime,
    _metric,
    _safe_name,
    _write_runtime_yaml,
)
from scripts.run_segmask_mainline_optimization import (  # noqa: E402
    _collect_external_predictions,
    _collect_internal_predictions,
    _evaluate_members,
    _members_from_reports,
    _report_from_scores,
    _select_threshold,
)
from src.metrics.calibration import apply_calibration, calibration_metrics, fit_platt  # noqa: E402
from src.models.roi_classifier_training import train_roi_classifier  # noqa: E402
from src.preprocess.mask_postprocess import postprocess_mask_channel  # noqa: E402
from src.reports.writers import write_csv, write_json, write_markdown  # noqa: E402
from src.utils.config import load_yaml  # noqa: E402


def _read_json(path: str | Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _fmt(value: Any) -> str:
    if value is None or value == "":
        return "n/a"
    if isinstance(value, float):
        return f"{value:.4f}"
    return str(value)


def _delta(candidate: dict[str, Any], baseline: dict[str, Any], block: str, metric: str) -> float | None:
    candidate_value = _metric(candidate, block, metric)
    baseline_value = _metric(baseline, block, metric)
    if candidate_value is None or baseline_value is None:
        return None
    return candidate_value - baseline_value


def _cal_metric(report: dict[str, Any], block: str, metric: str) -> float | None:
    value = report.get(block, {}).get(metric)
    return None if value is None else float(value)


def _runtime_report_from_scores(
    *,
    name: str,
    threshold: float,
    calibration: dict[str, Any] | None,
    internal_rows: list[dict[str, Any]],
    internal_scores: list[float],
    external_rows: list[dict[str, Any]],
    external_scores: list[float],
    members: list[dict[str, Any]],
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    calibrated_internal = apply_calibration(internal_scores, calibration)
    calibrated_external = apply_calibration(external_scores, calibration)
    y_internal = [int(row["label"]) for row in internal_rows]
    y_external = [int(row["label"]) for row in external_rows]
    payload = {
        "id": name,
        "status": "completed" if internal_rows and external_scores else "blocked_missing_predictions",
        "threshold": threshold,
        "calibration": calibration or {"method": "identity"},
        "members": members,
        "internal_lidc": _metrics_block(internal_rows, calibrated_internal, threshold) if internal_rows else {"sample_count": 0},
        "external_lndb": _metrics_block(external_rows, calibrated_external, threshold) if external_scores else {"sample_count": len(external_rows)},
        "internal_calibration": calibration_metrics(y_internal, calibrated_internal) if y_internal else {},
        "external_calibration": calibration_metrics(y_external, calibrated_external) if y_external and external_scores else {},
    }
    if extra:
        payload.update(extra)
    return payload


def _best(candidates: list[dict[str, Any]]) -> dict[str, Any] | None:
    promoted = [item for item in candidates if item.get("promotion_passed")]
    if not promoted:
        return None
    return max(
        promoted,
        key=lambda item: (
            _metric(item, "external_lndb", "auc") or -1.0,
            _metric(item, "external_lndb", "f1") or -1.0,
            _metric(item, "internal_lidc", "auc") or -1.0,
        ),
    )


def _second_round_gate(
    candidate: dict[str, Any],
    baseline: dict[str, Any],
    *,
    internal_auc_tolerance: float,
    sensitivity_drop_tolerance: float,
    calibration_stage: bool = False,
) -> tuple[bool, str]:
    candidate_internal_auc = _metric(candidate, "internal_lidc", "auc")
    baseline_internal_auc = _metric(baseline, "internal_lidc", "auc")
    if candidate_internal_auc is None or baseline_internal_auc is None:
        return False, "internal_lidc_auc_missing"
    if candidate_internal_auc < baseline_internal_auc - internal_auc_tolerance:
        return False, "internal_lidc_auc_below_tolerance_band"

    candidate_external_auc = _metric(candidate, "external_lndb", "auc")
    baseline_external_auc = _metric(baseline, "external_lndb", "auc")
    if candidate_external_auc is None or baseline_external_auc is None:
        return False, "external_lndb_auc_missing"
    if candidate_external_auc < baseline_external_auc:
        return False, "external_lndb_auc_below_baseline"

    candidate_external_f1 = _metric(candidate, "external_lndb", "f1")
    baseline_external_f1 = _metric(baseline, "external_lndb", "f1")
    if candidate_external_f1 is not None and baseline_external_f1 is not None and candidate_external_f1 < baseline_external_f1:
        return False, "external_f1_below_baseline"

    candidate_external_sens = _metric(candidate, "external_lndb", "sensitivity")
    baseline_external_sens = _metric(baseline, "external_lndb", "sensitivity")
    if (
        candidate_external_sens is not None
        and baseline_external_sens is not None
        and candidate_external_sens < baseline_external_sens - sensitivity_drop_tolerance
    ):
        return False, "external_sensitivity_drop_gt_tolerance"

    if calibration_stage:
        candidate_brier = _cal_metric(candidate, "internal_calibration", "brier")
        baseline_brier = _cal_metric(baseline, "internal_calibration", "brier")
        candidate_nll = _cal_metric(candidate, "internal_calibration", "nll")
        baseline_nll = _cal_metric(baseline, "internal_calibration", "nll")
        brier_ok = candidate_brier is not None and baseline_brier is not None and candidate_brier <= baseline_brier
        nll_ok = candidate_nll is not None and baseline_nll is not None and candidate_nll <= baseline_nll
        if not (brier_ok or nll_ok):
            return False, "calibration_metric_not_improved"
    return True, "passed"


def _fold_mean_metric(report: dict[str, Any], metric: str) -> float | None:
    summary = report.get("internal_lidc_fold_summary", {})
    value = summary.get(metric, {}).get("mean")
    return None if value is None else float(value)


def _runtime_baseline(config: dict[str, Any], runtime: dict[str, Any]) -> dict[str, Any]:
    return _evaluate_members(
        name="current_runtime_second_round_baseline",
        members=_members_from_runtime(runtime),
        data_cfg=config["data"],
        defaults=config["runtime_defaults"],
        threshold=float(runtime.get("threshold", config["runtime_defaults"].get("threshold", 0.5))),
        calibration=runtime.get("calibration"),
    )


def _normalize_old_candidate(
    *,
    source_report: Path,
    source_stage: str,
    candidate: dict[str, Any],
    baseline: dict[str, Any],
) -> dict[str, Any]:
    members = candidate.get("members") or []
    folds_available = sorted({str(member.get("fold")) for member in members if member.get("fold") is not None})
    fold_count = len(folds_available)
    fold_complete = fold_count >= 5
    blocked_reason = None if fold_complete else f"missing_full_5fold_only_{fold_count}_fold_available"
    return {
        "id": candidate.get("id", source_stage),
        "status": "blocked_missing_5fold" if not fold_complete else candidate.get("status", "completed"),
        "display_name": candidate.get("display_name", candidate.get("id", source_stage)),
        "changed_factor": candidate.get("changed_factor", source_stage),
        "source_stage": source_stage,
        "source_report_path": str(source_report).replace("\\", "/"),
        "historical_internal_auc": _metric(candidate, "internal_lidc", "auc"),
        "historical_external_auc": _metric(candidate, "external_lndb", "auc"),
        "historical_external_f1": _metric(candidate, "external_lndb", "f1"),
        "historical_internal_fold_mean_auc": _fold_mean_metric(candidate, "auc"),
        "available_fold_count": fold_count,
        "available_folds": folds_available,
        "requires_full_5fold_rerun": not fold_complete,
        "promotion_passed": False,
        "promotion_reason": blocked_reason or "historical_candidate_not_promoted_in_second_round_old_reeval",
        "baseline_reference": {
            "internal_auc": _metric(baseline, "internal_lidc", "auc"),
            "external_auc": _metric(baseline, "external_lndb", "auc"),
        },
    }


def _stage_old_reeval(config: dict[str, Any], runtime: dict[str, Any]) -> dict[str, Any]:
    baseline = _runtime_baseline(config, runtime)
    candidates: list[dict[str, Any]] = []
    for report_path_text in config.get("old_candidates", {}).get("report_paths", []):
        report_path = Path(report_path_text)
        if not report_path.exists():
            candidates.append(
                {
                    "id": report_path.stem,
                    "status": "blocked_missing_report",
                    "changed_factor": "historical_candidate_review",
                    "source_stage": report_path.stem,
                    "source_report_path": str(report_path).replace("\\", "/"),
                    "promotion_passed": False,
                    "promotion_reason": "historical_report_missing",
                }
            )
            continue
        report = _read_json(report_path)
        if report.get("stages"):
            for substage in report.get("stages", []):
                for candidate in substage.get("candidates", []):
                    candidates.append(
                        _normalize_old_candidate(
                            source_report=report_path,
                            source_stage=str(substage.get("stage", report_path.stem)),
                            candidate=candidate,
                            baseline=substage.get("baseline", baseline),
                        )
                    )
        else:
            for candidate in report.get("candidates", []):
                candidates.append(
                    _normalize_old_candidate(
                        source_report=report_path,
                        source_stage=str(report.get("stage", report_path.stem)),
                        candidate=candidate,
                        baseline=report.get("baseline", baseline),
                    )
                )
    return {
        "stage": "old_reeval",
        "baseline": baseline,
        "candidates": candidates,
        "best": {"status": "report_only_no_runtime_change"},
    }


def _calibrated_threshold(
    *,
    rows: list[dict[str, Any]],
    scores: list[float],
    threshold_mode: str,
    fixed_threshold: float,
    fit_platt_enabled: bool,
) -> tuple[float, dict[str, Any]]:
    y_true = [int(row["label"]) for row in rows]
    calibration = {"method": "identity"}
    calibration_input = scores
    if fit_platt_enabled and y_true:
        calibration = fit_platt(y_true, scores)
        calibration_input = apply_calibration(scores, calibration)
    threshold = _select_threshold(y_true, calibration_input, threshold_mode, fixed_threshold)
    return threshold, calibration


def _variant_with_dataset(
    variant: dict[str, Any],
    dataset_csv: str | Path,
    *,
    seed: int | None = None,
) -> dict[str, Any]:
    cloned = copy.deepcopy(variant)
    cloned.setdefault("training", {})
    cloned["training"]["roi_dataset_csv"] = str(dataset_csv).replace("\\", "/")
    if seed is not None:
        cloned["training"]["seed"] = int(seed)
        cloned["id"] = f"{cloned['id']}_seed{int(seed)}"
        cloned["display_name"] = f"{cloned.get('display_name', cloned['id'])} seed {int(seed)}"
    return cloned


def _write_route_temp_config(
    *,
    base_config: str | Path,
    dataset_csv: str | Path,
    training: dict[str, Any],
    output_path: str | Path,
) -> Path:
    import yaml

    payload = load_yaml(base_config)
    payload.setdefault("data", {})["roi_dataset_csv"] = str(dataset_csv).replace("\\", "/")
    payload.setdefault("data", {})["roi_dir"] = str(Path(dataset_csv).parent).replace("\\", "/")
    payload.setdefault("training", {}).update(training)
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(payload, sort_keys=False, allow_unicode=True), encoding="utf-8")
    return path


def _train_variant_for_dataset(
    config: dict[str, Any],
    variant: dict[str, Any],
    dataset_csv: str | Path,
    *,
    seed: int | None = None,
    skip_existing: bool = True,
    train_if_missing: bool = True,
) -> list[dict[str, Any]]:
    variant_cfg = _variant_with_dataset(variant, dataset_csv, seed=seed)
    output_dir = Path(config["experiment"]["output_dir"]) / "training" / variant_cfg["id"]
    base_config = config["experiment"]["base_train_config"]
    output_dir.mkdir(parents=True, exist_ok=True)
    reports: list[dict[str, Any]] = []
    for fold in config["data"].get("folds", [0, 1, 2, 3, 4]):
        training = copy.deepcopy(variant_cfg.get("training", {}))
        training["fold"] = int(fold)
        temp_config = _write_route_temp_config(
            base_config=base_config,
            dataset_csv=dataset_csv,
            training=training,
            output_path=output_dir / f"config_fold{fold}.yml",
        )
        report_path = output_dir / f"{variant_cfg['id']}_fold{fold}.json"
        if report_path.exists() and skip_existing:
            reports.append(_read_json(report_path))
        elif not train_if_missing:
            raise FileNotFoundError(f"Missing training report and train_if_missing=false: {report_path}")
        else:
            reports.append(train_roi_classifier(temp_config, report_path))
    return reports


def _blend_scores(score_groups: list[tuple[list[dict[str, Any]], list[float], float]]) -> tuple[list[dict[str, Any]], list[float]]:
    if not score_groups:
        return [], []
    rows = score_groups[0][0]
    if any(len(group_rows) != len(rows) for group_rows, _, _ in score_groups):
        raise ValueError("Cannot blend routes with different row counts.")
    weight_total = sum(weight for _, _, weight in score_groups)
    if weight_total <= 0:
        raise ValueError("Blend weights must sum to a positive value.")
    normalized = [(group_rows, group_scores, weight / weight_total) for group_rows, group_scores, weight in score_groups]
    stacked = np.stack([np.asarray(group_scores, dtype=np.float64) for _, group_scores, _ in normalized], axis=0)
    weights = np.asarray([weight for _, _, weight in normalized], dtype=np.float64)
    blended = np.average(stacked, axis=0, weights=weights).tolist()
    return rows, blended


def _stage_mixup_5fold(config: dict[str, Any], runtime: dict[str, Any]) -> dict[str, Any]:
    stage_cfg = config.get("mixup_5fold", {})
    baseline = _runtime_baseline(config, runtime)
    routes: dict[str, dict[str, Any]] = {}
    for variant in stage_cfg.get("variants", []):
        try:
            reports = _train_variant_for_dataset(
                config,
                variant,
                config["data"]["lidc_roi_dataset_csv"],
                skip_existing=bool(stage_cfg.get("skip_existing", True)),
                train_if_missing=bool(stage_cfg.get("train_if_missing", True)),
            )
        except Exception as exc:
            candidates = [
                {
                    "id": variant["id"],
                    "status": "blocked",
                    "changed_factor": variant.get("changed_factor", variant["id"]),
                    "promotion_passed": False,
                    "promotion_reason": f"training_or_evaluation_failed:{exc}",
                }
            ]
            routes[str(variant["id"])] = candidates[0]
            continue
        members = _members_from_reports(reports, config["runtime_defaults"]["timm_name"], int(config["runtime_defaults"]["channels"]))
        internal_rows, internal_scores = _collect_internal_predictions(members, config["data"], config["runtime_defaults"])
        external_rows, external_scores = _collect_external_predictions(members, config["data"], config["runtime_defaults"])
        threshold, calibration = _calibrated_threshold(
            rows=internal_rows,
            scores=internal_scores,
            threshold_mode=str(stage_cfg.get("threshold_mode", "fixed")),
            fixed_threshold=float(stage_cfg.get("threshold", runtime.get("threshold", 0.5))),
            fit_platt_enabled=bool(stage_cfg.get("fit_platt", True)),
        )
        route = _report_from_scores(
            name=variant["id"],
            threshold=threshold,
            calibration=calibration,
            internal_rows=internal_rows,
            internal_scores=internal_scores,
            external_rows=external_rows,
            external_scores=external_scores,
            members=members,
        )
        route["changed_factor"] = variant.get("changed_factor", variant["id"])
        route["training_variant"] = variant
        route["training_report_paths"] = [report.get("config_path", "") for report in reports]
        route["promotion_passed"], route["promotion_reason"] = _second_round_gate(
            route,
            baseline,
            internal_auc_tolerance=float(config["gate"]["internal_auc_tolerance"]),
            sensitivity_drop_tolerance=float(config["gate"]["external_sensitivity_drop_tolerance"]),
            calibration_stage=False,
        )
        routes[str(variant["id"])] = route

    candidates = list(routes.values())
    blend_cfg = stage_cfg.get("blend", {})
    if blend_cfg.get("enabled"):
        branch_weights = blend_cfg.get("branch_weights", {})
        members: list[dict[str, Any]] = []
        internal_groups: list[tuple[list[dict[str, Any]], list[float], float]] = []
        external_groups: list[tuple[list[dict[str, Any]], list[float], float]] = []
        for route_id, weight in branch_weights.items():
            route = routes.get(str(route_id))
            if route is None:
                continue
            route_members = route.get("members") or []
            if not route_members:
                continue
            members.extend(route_members)
            internal_rows, internal_scores = _collect_internal_predictions(route_members, config["data"], config["runtime_defaults"])
            external_rows, external_scores = _collect_external_predictions(route_members, config["data"], config["runtime_defaults"])
            internal_groups.append((internal_rows, internal_scores, float(weight)))
            external_groups.append((external_rows, external_scores, float(weight)))
        if internal_groups and external_groups:
            internal_rows, internal_scores = _blend_scores(internal_groups)
            external_rows, external_scores = _blend_scores(external_groups)
            threshold, calibration = _calibrated_threshold(
                rows=internal_rows,
                scores=internal_scores,
                threshold_mode=str(stage_cfg.get("threshold_mode", "fixed")),
                fixed_threshold=float(stage_cfg.get("threshold", runtime.get("threshold", 0.5))),
                fit_platt_enabled=bool(stage_cfg.get("fit_platt", True)),
            )
            candidate = _report_from_scores(
                name=str(blend_cfg.get("id", "mixup_blend_5fold")),
                threshold=threshold,
                calibration=calibration,
                internal_rows=internal_rows,
                internal_scores=internal_scores,
                external_rows=external_rows,
                external_scores=external_scores,
                members=members,
            )
            candidate["display_name"] = blend_cfg.get("display_name", candidate["id"])
            candidate["changed_factor"] = blend_cfg.get("changed_factor", "mixup_blend_5fold")
            flat_member_weights: list[float] = []
            for route_id, weight in branch_weights.items():
                route = routes.get(str(route_id))
                route_members = route.get("members") if isinstance(route, dict) else None
                if not route_members:
                    continue
                per_member = float(weight) / float(len(route_members))
                flat_member_weights.extend([per_member] * len(route_members))
            candidate["member_weights"] = flat_member_weights
            candidate["promotion_passed"], candidate["promotion_reason"] = _second_round_gate(
                candidate,
                baseline,
                internal_auc_tolerance=float(config["gate"]["internal_auc_tolerance"]),
                sensitivity_drop_tolerance=float(config["gate"]["external_sensitivity_drop_tolerance"]),
                calibration_stage=False,
            )
            candidates.append(candidate)

    return {
        "stage": "mixup_5fold",
        "baseline": baseline,
        "candidates": candidates,
        "best": _best(candidates) or {"status": "rejected_all"},
    }


def _build_shadow_dataset(config: dict[str, Any]) -> dict[str, Any]:
    stage_cfg = config.get("shadow_5fold", {})
    dataset_csv = Path(stage_cfg["shadow_dataset_csv"])
    report_path = Path(stage_cfg["shadow_build_report"])
    if dataset_csv.exists() and report_path.exists():
        return _read_json(report_path)

    from src.models.roi_segmenter import RoiSegmenterPredictor

    source_rows = [
        row
        for row in csv.DictReader(Path(config["data"]["lidc_base_dataset_csv"]).open("r", newline="", encoding="utf-8"))
        if row.get("label") in {"0", "1"} and Path(row.get("input_path", "")).exists()
    ]
    predictor = RoiSegmenterPredictor(
        checkpoint_path=stage_cfg["segmenter_checkpoint"],
        in_channels=int(stage_cfg.get("segmenter_input_channels", 5)),
        base_channels=int(stage_cfg.get("segmenter_base_channels", 24)),
        image_size=int(stage_cfg.get("segmenter_image_size", 128)),
        threshold=float(stage_cfg.get("segmenter_threshold", 0.5)),
    )
    output_dir = Path(stage_cfg["shadow_dataset_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    output_rows: list[dict[str, Any]] = []
    skipped: list[dict[str, Any]] = []

    for row in source_rows:
        input_path = Path(row["input_path"])
        sample_id = row.get("sample_id") or row.get("nodule_id") or input_path.stem
        try:
            stack = _load_image(input_path, int(config["runtime_defaults"]["channels"]) - 1)
            probability = predictor.predict_mask(input_path)
            processed, summary = postprocess_mask_channel(
                probability,
                {
                    "enabled": True,
                    "threshold": float(stage_cfg.get("segmenter_threshold", 0.5)),
                    "invalid_policy": "keep",
                    "largest_component_only": False,
                },
            )
            image = np.concatenate([stack.astype(np.float32), processed[None, :, :].astype(np.float32)], axis=0)
            output_path = output_dir / f"{_safe_name(sample_id)}.npz"
            np.savez_compressed(
                output_path,
                image=image.astype(np.float32),
                predicted_mask=processed.astype(np.float32),
                predicted_mask_probability=probability.astype(np.float32),
                source_roi_path=str(input_path).replace("\\", "/"),
            )
            new_row = dict(row)
            new_row["input_path"] = str(output_path).replace("\\", "/")
            new_row["input_type"] = "roi_2p5d_segmask_shadow_npz"
            new_row["mask_source"] = "roi_2p5d_unet_segmenter_predicted_shadow"
            new_row["mask_channel_kind"] = "binary_predicted_center_slice_shadow"
            new_row["channels"] = str(int(config["runtime_defaults"]["channels"]))
            new_row["status"] = "processed"
            new_row["shadow_mask_summary"] = json.dumps(summary, ensure_ascii=False)
            output_rows.append(new_row)
        except Exception as exc:
            skipped.append({"sample_id": sample_id, "reason": f"shadow_build_failed:{exc}"})

    fieldnames = list(output_rows[0].keys()) if output_rows else [
        "sample_id",
        "case_id",
        "patient_id",
        "nodule_id",
        "input_path",
        "input_type",
        "label",
        "fold",
        "mask_source",
        "mask_channel_kind",
        "channels",
        "status",
    ]
    write_csv(dataset_csv, output_rows, fieldnames)
    report = {
        "status": "completed" if output_rows else "blocked_no_shadow_rows",
        "shadow_dataset_csv": str(dataset_csv).replace("\\", "/"),
        "output_row_count": len(output_rows),
        "skipped_count": len(skipped),
        "skipped_sample": skipped[:20],
    }
    write_json(report_path, report)
    return report


def _stage_shadow_5fold(config: dict[str, Any], runtime: dict[str, Any]) -> dict[str, Any]:
    baseline = _runtime_baseline(config, runtime)
    stage_cfg = config.get("shadow_5fold", {})
    shadow_report = _build_shadow_dataset(config)
    if shadow_report.get("status") != "completed":
        candidate = {
            "id": str(stage_cfg.get("variant", {}).get("id", "predicted_mask_shadow_5fold")),
            "status": "blocked",
            "changed_factor": stage_cfg.get("variant", {}).get("changed_factor", "predicted_mask_shadow_set"),
            "promotion_passed": False,
            "promotion_reason": shadow_report.get("status", "shadow_dataset_blocked"),
            "shadow_dataset_report": shadow_report,
        }
        return {
            "stage": "shadow_5fold",
            "baseline": baseline,
            "candidates": [candidate],
            "best": {"status": "rejected_all"},
        }

    variant = stage_cfg["variant"]
    try:
        reports = _train_variant_for_dataset(
            config,
            variant,
            stage_cfg["shadow_dataset_csv"],
            skip_existing=bool(stage_cfg.get("skip_existing", True)),
            train_if_missing=bool(stage_cfg.get("train_if_missing", True)),
        )
    except Exception as exc:
        candidate = {
            "id": str(variant.get("id", "predicted_mask_shadow_5fold")),
            "status": "blocked",
            "changed_factor": variant.get("changed_factor", "predicted_mask_shadow_set"),
            "promotion_passed": False,
            "promotion_reason": f"training_or_evaluation_failed:{exc}",
            "shadow_dataset_report": shadow_report,
        }
        return {
            "stage": "shadow_5fold",
            "baseline": baseline,
            "candidates": [candidate],
            "best": {"status": "rejected_all"},
        }
    members = _members_from_reports(reports, config["runtime_defaults"]["timm_name"], int(config["runtime_defaults"]["channels"]))
    data_cfg = dict(config["data"])
    data_cfg["lidc_roi_dataset_csv"] = stage_cfg["shadow_dataset_csv"]
    internal_rows, internal_scores = _collect_internal_predictions(members, data_cfg, config["runtime_defaults"])
    external_rows, external_scores = _collect_external_predictions(members, config["data"], config["runtime_defaults"])
    threshold, calibration = _calibrated_threshold(
        rows=internal_rows,
        scores=internal_scores,
        threshold_mode=str(stage_cfg.get("threshold_mode", "fixed")),
        fixed_threshold=float(stage_cfg.get("threshold", runtime.get("threshold", 0.5))),
        fit_platt_enabled=bool(stage_cfg.get("fit_platt", True)),
    )
    candidate = _report_from_scores(
        name=variant["id"],
        threshold=threshold,
        calibration=calibration,
        internal_rows=internal_rows,
        internal_scores=internal_scores,
        external_rows=external_rows,
        external_scores=external_scores,
        members=members,
    )
    candidate["changed_factor"] = variant.get("changed_factor", variant["id"])
    candidate["training_variant"] = variant
    candidate["training_report_paths"] = [report.get("config_path", "") for report in reports]
    candidate["shadow_dataset_report"] = shadow_report
    candidate["promotion_passed"], candidate["promotion_reason"] = _second_round_gate(
        candidate,
        baseline,
        internal_auc_tolerance=float(config["gate"]["internal_auc_tolerance"]),
        sensitivity_drop_tolerance=float(config["gate"]["external_sensitivity_drop_tolerance"]),
        calibration_stage=False,
    )
    return {
        "stage": "shadow_5fold",
        "baseline": baseline,
        "candidates": [candidate],
        "best": candidate if candidate.get("promotion_passed") else {"status": "rejected_all"},
    }


def _compatible_seed_reports(config: dict[str, Any], reports: list[dict[str, Any]]) -> list[dict[str, Any]]:
    compatible: list[dict[str, Any]] = []
    shapes: dict[str, tuple[int, ...]] | None = None
    try:
        import torch
    except Exception:
        return []
    for report in reports:
        checkpoint_path = report.get("checkpoint_path")
        if not checkpoint_path or not Path(checkpoint_path).exists():
            continue
        state = torch.load(checkpoint_path, map_location="cpu")
        state_dict = state.get("state_dict") if isinstance(state, dict) else None
        if not isinstance(state_dict, dict):
            continue
        report_shapes = {key: tuple(value.shape) for key, value in state_dict.items()}
        if shapes is None:
            shapes = report_shapes
        if report_shapes == shapes:
            compatible.append(report)
    return compatible


def _write_soup_checkpoint(reports: list[dict[str, Any]], output_path: str | Path) -> Path:
    import torch

    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    states = [torch.load(report["checkpoint_path"], map_location="cpu") for report in reports]
    state_dicts = [state["state_dict"] for state in states]
    averaged: dict[str, Any] = {}
    for key in state_dicts[0]:
        averaged[key] = torch.stack([state_dict[key].to(dtype=torch.float32) for state_dict in state_dicts], dim=0).mean(dim=0)
    payload = dict(states[0])
    payload["state_dict"] = averaged
    payload["soup_members"] = [str(report["checkpoint_path"]).replace("\\", "/") for report in reports]
    payload["soup_method"] = "uniform_same_recipe_seed_average"
    torch.save(payload, output)
    return output


def _stage_seed_soup(config: dict[str, Any], runtime: dict[str, Any]) -> dict[str, Any]:
    baseline = _runtime_baseline(config, runtime)
    stage_cfg = config.get("seed_soup", {})
    variant = stage_cfg["variant"]
    all_reports: list[dict[str, Any]] = []
    try:
        for seed in stage_cfg.get("seeds", []):
            all_reports.extend(
                _train_variant_for_dataset(
                    config,
                    variant,
                    config["data"]["lidc_roi_dataset_csv"],
                    seed=int(seed),
                    skip_existing=bool(stage_cfg.get("skip_existing", True)),
                    train_if_missing=bool(stage_cfg.get("train_if_missing", True)),
                )
            )
    except Exception as exc:
        candidate = {
            "id": f"{variant['id']}_uniform_soup",
            "status": "blocked",
            "changed_factor": variant.get("changed_factor", variant["id"]),
            "promotion_passed": False,
            "promotion_reason": f"training_or_checkpoint_collection_failed:{exc}",
        }
        return {
            "stage": "seed_soup",
            "baseline": baseline,
            "candidates": [candidate],
            "best": {"status": "rejected_all"},
        }

    by_fold: dict[str, list[dict[str, Any]]] = {}
    for report in all_reports:
        fold = str(report.get("fold", ""))
        by_fold.setdefault(fold, []).append(report)

    soup_members: list[dict[str, Any]] = []
    soup_paths: list[str] = []
    blocked_folds: list[str] = []
    for fold in [str(item) for item in stage_cfg.get("folds", config["data"].get("folds", [0, 1, 2, 3, 4]))]:
        compatible = _compatible_seed_reports(config, by_fold.get(fold, []))
        if len(compatible) < int(stage_cfg.get("min_members_per_fold", 2)):
            blocked_folds.append(fold)
            continue
        soup_path = _write_soup_checkpoint(
            compatible,
            Path(stage_cfg["soup_checkpoint_dir"]) / f"{variant['id']}_fold{fold}_soup.pt",
        )
        soup_paths.append(str(soup_path).replace("\\", "/"))
        soup_members.append(
            {
                "id": soup_path.stem,
                "fold": int(fold),
                "timm_name": config["runtime_defaults"]["timm_name"],
                "checkpoint_path": str(soup_path).replace("\\", "/"),
                "channels": int(config["runtime_defaults"]["channels"]),
            }
        )

    if blocked_folds or len(soup_members) < 5:
        candidate = {
            "id": f"{variant['id']}_uniform_soup",
            "status": "blocked_missing_seed_coverage",
            "changed_factor": variant.get("changed_factor", variant["id"]),
            "blocked_folds": blocked_folds,
            "available_soup_members": len(soup_members),
            "promotion_passed": False,
            "promotion_reason": "missing_standard_same_recipe_multi_seed_coverage",
        }
        return {
            "stage": "seed_soup",
            "baseline": baseline,
            "candidates": [candidate],
            "best": {"status": "rejected_all"},
        }

    internal_rows, internal_scores = _collect_internal_predictions(soup_members, config["data"], config["runtime_defaults"])
    external_rows, external_scores = _collect_external_predictions(soup_members, config["data"], config["runtime_defaults"])
    threshold, calibration = _calibrated_threshold(
        rows=internal_rows,
        scores=internal_scores,
        threshold_mode=str(stage_cfg.get("threshold_mode", "fixed")),
        fixed_threshold=float(stage_cfg.get("threshold", runtime.get("threshold", 0.5))),
        fit_platt_enabled=bool(stage_cfg.get("fit_platt", True)),
    )
    candidate = _report_from_scores(
        name=f"{variant['id']}_uniform_soup",
        threshold=threshold,
        calibration=calibration,
        internal_rows=internal_rows,
        internal_scores=internal_scores,
        external_rows=external_rows,
        external_scores=external_scores,
        members=soup_members,
    )
    candidate["changed_factor"] = variant.get("changed_factor", variant["id"])
    candidate["soup_checkpoint_paths"] = soup_paths
    candidate["promotion_passed"], candidate["promotion_reason"] = _second_round_gate(
        candidate,
        baseline,
        internal_auc_tolerance=float(config["gate"]["internal_auc_tolerance"]),
        sensitivity_drop_tolerance=float(config["gate"]["external_sensitivity_drop_tolerance"]),
        calibration_stage=False,
    )
    return {
        "stage": "seed_soup",
        "baseline": baseline,
        "candidates": [candidate],
        "best": candidate if candidate.get("promotion_passed") else {"status": "rejected_all"},
    }


def _apply_best_to_runtime(runtime: dict[str, Any], stage: dict[str, Any]) -> dict[str, Any]:
    best = stage.get("best", {})
    if not best or best.get("status") == "rejected_all":
        return runtime
    updated = dict(runtime)
    updated["model_version"] = f"{runtime.get('model_version', 'mainline')}-{stage['stage']}"
    updated["threshold"] = float(best.get("threshold", runtime.get("threshold", 0.5)))
    updated["threshold_source"] = f"{stage['stage']}:{best.get('id')}"
    if best.get("calibration"):
        updated["calibration"] = best["calibration"]
    if best.get("members"):
        updated["model_members"] = best["members"]
        if isinstance(best.get("member_weights"), list) and len(best["member_weights"]) == len(best["members"]):
            updated["member_weights"] = [float(item) for item in best["member_weights"]]
        else:
            updated["member_weights"] = [1.0 / len(best["members"]) for _ in best["members"]]
        updated["member_weight_source"] = stage["stage"]
    if best.get("training_variant"):
        updated["training_context"] = {
            "stage": stage["stage"],
            "variant_id": best["training_variant"].get("id"),
            "training": best["training_variant"].get("training", {}),
        }
    return updated


def _summary_rows(stages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for stage in stages:
        baseline = stage.get("baseline", {})
        best_id = stage.get("best", {}).get("id")
        for candidate in stage.get("candidates", []):
            merged = bool(candidate.get("promotion_passed")) and candidate.get("id") == best_id
            passed_not_selected = bool(candidate.get("promotion_passed")) and not merged
            rows.append(
                {
                    "stage": stage["stage"],
                    "candidate": candidate.get("id"),
                    "changed_factor": candidate.get("changed_factor"),
                    "status": candidate.get("status", "completed"),
                    "available_fold_count": candidate.get("available_fold_count"),
                    "lidc_auc": _metric(candidate, "internal_lidc", "auc"),
                    "lidc_auc_delta": _delta(candidate, baseline, "internal_lidc", "auc"),
                    "lndb_auc": _metric(candidate, "external_lndb", "auc"),
                    "lndb_auc_delta": _delta(candidate, baseline, "external_lndb", "auc"),
                    "lndb_f1": _metric(candidate, "external_lndb", "f1"),
                    "lndb_f1_delta": _delta(candidate, baseline, "external_lndb", "f1"),
                    "lndb_sensitivity": _metric(candidate, "external_lndb", "sensitivity"),
                    "lndb_sensitivity_delta": _delta(candidate, baseline, "external_lndb", "sensitivity"),
                    "decision": "merged" if merged else "passed_not_selected" if passed_not_selected else "dropped",
                    "reason": candidate.get("promotion_reason"),
                    "runtime_effect": "updates_runtime" if merged else "report_only",
                }
            )
    return rows


def _markdown_table(rows: list[dict[str, Any]]) -> str:
    lines = [
        "| Stage | Candidate | Factor | Status | Folds | LIDC dAUC | LDNb dAUC | LDNb dF1 | LDNb dSens | Decision | Reason |",
        "| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | --- | --- |",
    ]
    for row in rows:
        lines.append(
            "| "
            + " | ".join(
                [
                    str(row.get("stage")),
                    str(row.get("candidate")),
                    str(row.get("changed_factor")),
                    str(row.get("status")),
                    _fmt(row.get("available_fold_count")),
                    _fmt(row.get("lidc_auc_delta")),
                    _fmt(row.get("lndb_auc_delta")),
                    _fmt(row.get("lndb_f1_delta")),
                    _fmt(row.get("lndb_sensitivity_delta")),
                    str(row.get("decision")),
                    str(row.get("reason")),
                ]
            )
            + " |"
        )
    return "\n".join(lines)


def _write_stage_report(config: dict[str, Any], stage: dict[str, Any]) -> None:
    out_dir = Path(config["experiment"]["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    write_json(out_dir / f"{stage['stage']}_summary.json", stage)
    rows = _summary_rows([stage])
    write_csv(out_dir / f"{stage['stage']}_summary.csv", rows, list(rows[0].keys()) if rows else ["stage", "candidate"])
    write_markdown(
        out_dir / f"{stage['stage']}_summary.md",
        f"{stage['stage']} Summary",
        {
            "Boundary": config["experiment"].get("boundary", ""),
            "Decision Table": _markdown_table(rows),
        },
    )


def _write_summary(config: dict[str, Any], stages: list[dict[str, Any]], runtime: dict[str, Any], config_path: str | Path) -> dict[str, Any]:
    out_cfg = config["experiment"]
    rows = _summary_rows(stages)
    promoted_runtime_path = Path(out_cfg["output_dir"]) / "promoted_runtime.yml"
    _write_runtime_yaml(promoted_runtime_path, runtime)
    summary = {
        "config_path": str(config_path).replace("\\", "/"),
        "boundary": out_cfg.get("boundary", ""),
        "stages": stages,
        "summary_rows": rows,
        "promoted_runtime": runtime,
        "promoted_runtime_path": str(promoted_runtime_path).replace("\\", "/"),
        "runtime_config_path": out_cfg["runtime_config"],
    }
    write_json(out_cfg["summary_json"], summary)
    write_csv(out_cfg["summary_csv"], rows, list(rows[0].keys()) if rows else ["stage", "candidate"])
    write_markdown(
        out_cfg["summary_md"],
        "Second-Round Refinement Summary",
        {
            "Boundary": out_cfg.get("boundary", ""),
            "Merge And Drop Summary": _markdown_table(rows),
            "Promoted Runtime": f"```json\n{json.dumps(runtime, ensure_ascii=False, indent=2)}\n```",
        },
    )
    return summary


def promote_runtime(summary: dict[str, Any]) -> Path:
    import yaml

    runtime_config_path = Path(summary["runtime_config_path"])
    payload = load_yaml(runtime_config_path)
    payload["runtime"] = summary["promoted_runtime"]
    runtime_config_path.write_text(yaml.safe_dump(payload, sort_keys=False, allow_unicode=True), encoding="utf-8")
    return runtime_config_path


def run(config_path: str | Path, *, stage: str = "all", promote: bool = False) -> dict[str, Any]:
    config = load_yaml(config_path)
    runtime = dict(load_yaml(config["experiment"]["runtime_config"])["runtime"])
    stage_fns = {
        "old_reeval": _stage_old_reeval,
        "mixup_5fold": _stage_mixup_5fold,
        "shadow_5fold": _stage_shadow_5fold,
        "seed_soup": _stage_seed_soup,
    }
    selected = list(stage_fns) if stage == "all" else [stage]
    stages: list[dict[str, Any]] = []
    for stage_name in selected:
        stage_report = stage_fns[stage_name](config, runtime)
        stages.append(stage_report)
        _write_stage_report(config, stage_report)
        runtime = _apply_best_to_runtime(runtime, stage_report)
    summary = _write_summary(config, stages, runtime, config_path)
    if promote:
        promote_runtime(summary)
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Run the second-round refinement pipeline for the 6-channel project mainline.")
    parser.add_argument("--config", default="configs/experiments/second_round_refinement.yml")
    parser.add_argument("--stage", choices=["all", "old_reeval", "mixup_5fold", "shadow_5fold", "seed_soup"], default="all")
    parser.add_argument("--promote-runtime", action="store_true")
    args = parser.parse_args()
    summary = run(args.config, stage=args.stage, promote=args.promote_runtime)
    print(
        json.dumps(
            {
                "summary_json": load_yaml(args.config)["experiment"]["summary_json"],
                "promoted_runtime_path": summary["promoted_runtime_path"],
                "runtime_promoted": bool(args.promote_runtime),
                "rows": summary["summary_rows"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
    raise SystemExit(main())
