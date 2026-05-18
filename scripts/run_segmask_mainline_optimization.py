from __future__ import annotations

import argparse
import copy
import hashlib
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


def _write_temp_config(base_config: str | Path, training: dict[str, Any], output_path: str | Path) -> Path:
    import yaml

    payload = load_yaml(base_config)
    payload.setdefault("training", {}).update(training)
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(payload, sort_keys=False, allow_unicode=True), encoding="utf-8")
    return path


def _fmt(value: Any) -> str:
    if value is None or value == "":
        return "n/a"
    if isinstance(value, float):
        return f"{value:.4f}"
    return str(value)


def _delta(candidate: dict[str, Any], baseline: dict[str, Any], block: str, metric: str) -> float | None:
    value = _metric(candidate, block, metric)
    base = _metric(baseline, block, metric)
    if value is None or base is None:
        return None
    return value - base


def _metric(report: dict[str, Any], block: str, metric: str) -> float | None:
    value = report.get(block, {}).get("metrics", {}).get(metric)
    return None if value is None else float(value)


def _safe_name(value: str) -> str:
    return "".join(ch if ch.isalnum() or ch in {"-", "_", "."} else "_" for ch in value)


def _rows_fingerprint(rows: list[dict[str, Any]], members: list[dict[str, Any]]) -> str:
    h = hashlib.sha256()
    h.update(json.dumps(members, sort_keys=True, ensure_ascii=False).encode("utf-8"))
    for row in rows:
        h.update(str(row.get("sample_id") or row.get("nodule_id") or row.get("input_path")).encode("utf-8"))
        h.update(str(row.get("input_path", "")).encode("utf-8"))
    return h.hexdigest()[:16]


def _predict_member_cached(
    *,
    member: dict[str, Any],
    rows: list[dict[str, Any]],
    views: list[dict[str, Any]],
    batch_size: int,
    device: str,
    cache_dir: Path,
    dataset_id: str,
) -> list[float]:
    cache_dir.mkdir(parents=True, exist_ok=True)
    fingerprint = _rows_fingerprint(rows, [member])
    cache_path = cache_dir / f"{_safe_name(dataset_id)}__{_safe_name(str(member.get('id') or Path(member['checkpoint_path']).stem))}__{fingerprint}.npy"
    if cache_path.exists():
        values = np.load(cache_path).astype(np.float64).tolist()
        if len(values) == len(rows):
            return [float(item) for item in values]
    scores = _predict_member(member, rows, views, batch_size, device)
    np.save(cache_path, np.asarray(scores, dtype=np.float32))
    return [float(item) for item in scores]


def _cal_metric(report: dict[str, Any], block: str, metric: str) -> float | None:
    value = report.get(block, {}).get(metric)
    return None if value is None else float(value)


def _members_from_runtime(runtime: dict[str, Any]) -> list[dict[str, Any]]:
    return list(runtime.get("model_members") or [])


def _select_threshold(y_true: list[int], scores: list[float], mode: str, fixed: float) -> float:
    if mode == "fixed":
        return fixed
    sweep = threshold_sweep(y_true, scores)
    if mode == "youden":
        return float(max(sweep, key=lambda row: (row.get("sensitivity") or 0.0) + (row.get("specificity") or 0.0) - 1.0)["threshold"])
    if mode == "best_f1":
        return float(max(sweep, key=lambda row: row.get("f1") if row.get("f1") is not None else -1.0)["threshold"])
    if mode == "high_sensitivity":
        candidates = [row for row in sweep if (row.get("sensitivity") or 0.0) >= 0.85]
        if not candidates:
            return fixed
        return float(max(candidates, key=lambda row: row.get("specificity") or -1.0)["threshold"])
    raise ValueError(f"Unsupported threshold mode: {mode}")


def _evaluate_members(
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
    folds = [str(item) for item in data_cfg.get("folds", [0, 1, 2, 3, 4])]
    cache_dir = Path("artifacts/reports/segmask_mainline_prediction_cache") / _safe_name(name)

    internal_rows: list[dict[str, Any]] = []
    internal_scores: list[float] = []
    fold_reports: list[dict[str, Any]] = []
    for fold in folds:
        rows = _lidc_rows(data_cfg["lidc_roi_dataset_csv"], fold)
        fold_members = [member for member in members if str(member.get("fold", "")) == fold and Path(member.get("checkpoint_path", "")).exists()]
        if not fold_members:
            fold_reports.append({"fold": fold, "status": "blocked_missing_checkpoint", "sample_count": len(rows)})
            continue
        member_scores = [
            _predict_member_cached(
                member=member,
                rows=rows,
                views=views,
                batch_size=batch_size,
                device=device,
                cache_dir=cache_dir,
                dataset_id=f"{name}_lidc_fold{fold}",
            )
            for member in fold_members
        ]
        scores = np.mean(np.asarray(member_scores, dtype=np.float32), axis=0).tolist()
        scores = apply_calibration(scores, calibration)
        internal_rows.extend(rows)
        internal_scores.extend(scores)
        fold_reports.append(
            {
                "fold": fold,
                "status": "completed",
                "sample_count": len(rows),
                "members": [member["id"] for member in fold_members],
                "metrics": binary_metrics([int(row["label"]) for row in rows], scores, threshold=threshold),
            }
        )

    external_rows = _external_rows(data_cfg.get("lndb_labeled_roi_metadata_csv", ""))
    external_scores: list[float] = []
    external_members = [member for member in members if Path(member.get("checkpoint_path", "")).exists()]
    if external_rows and external_members:
        external_scores_by_member = [
            _predict_member_cached(
                member=member,
                rows=external_rows,
                views=views,
                batch_size=batch_size,
                device=device,
                cache_dir=cache_dir,
                dataset_id=f"{name}_lndb",
            )
            for member in external_members
        ]
        external_scores = np.mean(np.asarray(external_scores_by_member, dtype=np.float32), axis=0).tolist()
        external_scores = apply_calibration(external_scores, calibration)

    y_internal = [int(row["label"]) for row in internal_rows]
    y_external = [int(row["label"]) for row in external_rows]
    return {
        "id": name,
        "status": "completed" if internal_rows and external_scores else "blocked_missing_predictions",
        "device": device,
        "threshold": threshold,
        "calibration": calibration or {"method": "identity"},
        "members": members,
        "fold_reports": fold_reports,
        "internal_lidc": _metrics_block(internal_rows, internal_scores, threshold) if internal_rows else {"sample_count": 0},
        "external_lndb": _metrics_block(external_rows, external_scores, threshold) if external_scores else {"sample_count": len(external_rows)},
        "internal_calibration": calibration_metrics(y_internal, internal_scores) if y_internal else {},
        "external_calibration": calibration_metrics(y_external, external_scores) if y_external and external_scores else {},
    }


def _collect_internal_predictions(members: list[dict[str, Any]], data_cfg: dict[str, Any], defaults: dict[str, Any]) -> tuple[list[dict[str, Any]], list[float]]:
    import torch

    device_policy = defaults.get("device_policy", "auto")
    device = "cuda" if device_policy == "auto" and torch.cuda.is_available() else "cpu"
    if device_policy in {"cpu", "cuda"}:
        device = device_policy
    views = defaults.get("tta_views") or [{"name": "identity", "crop_pct": 1.0}]
    batch_size = int(defaults.get("batch_size", 16))
    cache_dir = Path("artifacts/reports/segmask_mainline_prediction_cache") / "collect_internal"
    rows_all: list[dict[str, Any]] = []
    scores_all: list[float] = []
    for fold in [str(item) for item in data_cfg.get("folds", [0, 1, 2, 3, 4])]:
        rows = _lidc_rows(data_cfg["lidc_roi_dataset_csv"], fold)
        fold_members = [member for member in members if str(member.get("fold", "")) == fold and Path(member.get("checkpoint_path", "")).exists()]
        if not fold_members:
            continue
        scores_by_member = [
            _predict_member_cached(
                member=member,
                rows=rows,
                views=views,
                batch_size=batch_size,
                device=device,
                cache_dir=cache_dir,
                dataset_id=f"lidc_fold{fold}",
            )
            for member in fold_members
        ]
        rows_all.extend(rows)
        scores_all.extend(np.mean(np.asarray(scores_by_member, dtype=np.float32), axis=0).tolist())
    return rows_all, scores_all


def _collect_external_predictions(members: list[dict[str, Any]], data_cfg: dict[str, Any], defaults: dict[str, Any]) -> tuple[list[dict[str, Any]], list[float]]:
    import torch

    device_policy = defaults.get("device_policy", "auto")
    device = "cuda" if device_policy == "auto" and torch.cuda.is_available() else "cpu"
    if device_policy in {"cpu", "cuda"}:
        device = device_policy
    rows = _external_rows(data_cfg.get("lndb_labeled_roi_metadata_csv", ""))
    usable_members = [member for member in members if Path(member.get("checkpoint_path", "")).exists()]
    if not rows or not usable_members:
        return rows, []
    views = defaults.get("tta_views") or [{"name": "identity", "crop_pct": 1.0}]
    batch_size = int(defaults.get("batch_size", 16))
    cache_dir = Path("artifacts/reports/segmask_mainline_prediction_cache") / "collect_external"
    scores_by_member = [
        _predict_member_cached(
            member=member,
            rows=rows,
            views=views,
            batch_size=batch_size,
            device=device,
            cache_dir=cache_dir,
            dataset_id="lndb",
        )
        for member in usable_members
    ]
    return rows, np.mean(np.asarray(scores_by_member, dtype=np.float32), axis=0).tolist()


def _collect_weighted_predictions(
    members: list[dict[str, Any]],
    rows: list[dict[str, Any]],
    defaults: dict[str, Any],
    weights: list[float],
) -> list[float]:
    import torch

    device_policy = defaults.get("device_policy", "auto")
    device = "cuda" if device_policy == "auto" and torch.cuda.is_available() else "cpu"
    if device_policy in {"cpu", "cuda"}:
        device = device_policy
    usable_members = [member for member in members if Path(member.get("checkpoint_path", "")).exists()]
    if not rows or not usable_members:
        return []
    member_weights = np.asarray(weights[: len(usable_members)], dtype=np.float32)
    if not np.isfinite(member_weights).all() or float(member_weights.sum()) <= 0:
        member_weights = np.ones(len(usable_members), dtype=np.float32)
    member_weights = member_weights / member_weights.sum()
    views = defaults.get("tta_views") or [{"name": "identity", "crop_pct": 1.0}]
    batch_size = int(defaults.get("batch_size", 16))
    cache_dir = Path("artifacts/reports/segmask_mainline_prediction_cache") / "collect_weighted"
    scores_by_member = [
        _predict_member_cached(
            member=member,
            rows=rows,
            views=views,
            batch_size=batch_size,
            device=device,
            cache_dir=cache_dir,
            dataset_id="weighted",
        )
        for member in usable_members
    ]
    return np.average(np.asarray(scores_by_member, dtype=np.float32), axis=0, weights=member_weights).tolist()


def _report_from_scores(
    *,
    name: str,
    threshold: float,
    calibration: dict[str, Any] | None,
    internal_rows: list[dict[str, Any]],
    internal_scores: list[float],
    external_rows: list[dict[str, Any]],
    external_scores: list[float],
    members: list[dict[str, Any]],
) -> dict[str, Any]:
    calibrated_internal = apply_calibration(internal_scores, calibration)
    calibrated_external = apply_calibration(external_scores, calibration)
    y_internal = [int(row["label"]) for row in internal_rows]
    y_external = [int(row["label"]) for row in external_rows]
    return {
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


def _gate(candidate: dict[str, Any], baseline: dict[str, Any], *, calibration_stage: bool, sensitivity_drop_tolerance: float) -> tuple[bool, str]:
    for block in ["internal_lidc", "external_lndb"]:
        c_auc = _metric(candidate, block, "auc")
        b_auc = _metric(baseline, block, "auc")
        if c_auc is None or b_auc is None:
            return False, f"{block}_auc_missing"
        if c_auc < b_auc:
            return False, f"{block}_auc_below_baseline"
    c_f1 = _metric(candidate, "external_lndb", "f1")
    b_f1 = _metric(baseline, "external_lndb", "f1")
    if c_f1 is not None and b_f1 is not None and c_f1 < b_f1:
        return False, "external_f1_below_baseline"
    c_sens = _metric(candidate, "external_lndb", "sensitivity")
    b_sens = _metric(baseline, "external_lndb", "sensitivity")
    if c_sens is not None and b_sens is not None and c_sens < b_sens - sensitivity_drop_tolerance:
        return False, "external_sensitivity_drop_gt_tolerance"
    if calibration_stage:
        c_brier = _cal_metric(candidate, "internal_calibration", "brier")
        b_brier = _cal_metric(baseline, "internal_calibration", "brier")
        c_nll = _cal_metric(candidate, "internal_calibration", "nll")
        b_nll = _cal_metric(baseline, "internal_calibration", "nll")
        brier_ok = c_brier is not None and b_brier is not None and c_brier <= b_brier
        nll_ok = c_nll is not None and b_nll is not None and c_nll <= b_nll
        if not (brier_ok or nll_ok):
            return False, "calibration_metric_not_improved"
    return True, "passed"


def _best(candidates: list[dict[str, Any]]) -> dict[str, Any] | None:
    promoted = [item for item in candidates if item.get("promotion_passed")]
    if not promoted:
        return None
    threshold_priority = {"high_sensitivity": 0, "youden": 1, "fixed": 2, "best_f1": 3}
    return max(
        promoted,
        key=lambda item: (
            _metric(item, "external_lndb", "auc") or -1.0,
            _metric(item, "external_lndb", "f1") or -1.0,
            _metric(item, "internal_lidc", "auc") or -1.0,
            threshold_priority.get(str(item.get("threshold_mode", "")), 0),
        ),
    )


def _find_variant(config: dict[str, Any], variant_id: str) -> dict[str, Any]:
    for variant in config.get("training_variants", []):
        if str(variant.get("id")) == str(variant_id):
            return variant
    raise ValueError(f"No training variant matched: {variant_id}")


def _stage_threshold(config: dict[str, Any], runtime: dict[str, Any]) -> dict[str, Any]:
    data_cfg = config["data"]
    defaults = config["defaults"]
    members = _members_from_runtime(runtime)
    internal_rows, internal_scores = _collect_internal_predictions(members, data_cfg, defaults)
    external_rows, external_scores = _collect_external_predictions(members, data_cfg, defaults)
    baseline = _report_from_scores(
        name="current_runtime_threshold",
        threshold=float(runtime.get("threshold", 0.5)),
        calibration=runtime.get("calibration"),
        internal_rows=internal_rows,
        internal_scores=internal_scores,
        external_rows=external_rows,
        external_scores=external_scores,
        members=members,
    )
    y_internal = [int(row["label"]) for row in internal_rows]
    platt = fit_platt(y_internal, internal_scores)
    candidates: list[dict[str, Any]] = []
    for calibration in [{"method": "identity"}, platt]:
        calibrated = apply_calibration(internal_scores, calibration)
        for mode in ["fixed", "youden", "best_f1", "high_sensitivity"]:
            threshold = _select_threshold(y_internal, calibrated, mode, float(runtime.get("threshold", 0.5)))
            candidate = _report_from_scores(
                name=f"{calibration.get('method', 'identity')}_{mode}",
                threshold=threshold,
                calibration=calibration,
                internal_rows=internal_rows,
                internal_scores=internal_scores,
                external_rows=external_rows,
                external_scores=external_scores,
                members=members,
            )
            candidate["changed_factor"] = "threshold_calibration_only"
            candidate["threshold_mode"] = mode
            candidate["promotion_passed"], candidate["promotion_reason"] = _gate(
                candidate,
                baseline,
                calibration_stage=True,
                sensitivity_drop_tolerance=float(defaults.get("sensitivity_drop_tolerance", 0.03)),
            )
            candidates.append(candidate)
    best = _best(candidates)
    return {"stage": "operating_point", "baseline": baseline, "candidates": candidates, "best": best or {"status": "rejected_all"}}


def _train_variant(config: dict[str, Any], variant: dict[str, Any]) -> list[dict[str, Any]]:
    output_dir = Path(config["experiment"]["output_dir"]) / "training" / variant["id"]
    base_config = config["experiment"]["base_train_config"]
    output_dir.mkdir(parents=True, exist_ok=True)
    reports = []
    for fold in config["data"].get("folds", [0, 1, 2, 3, 4]):
        training = copy.deepcopy(variant.get("training", {}))
        training["fold"] = int(fold)
        temp_config = _write_temp_config(base_config, training, output_dir / f"config_fold{fold}.yml")
        report_path = output_dir / f"{variant['id']}_fold{fold}.json"
        if report_path.exists() and bool(config.get("training", {}).get("skip_existing", True)):
            reports.append(_read_json(report_path))
        else:
            reports.append(train_roi_classifier(temp_config, report_path))
    return reports


def _members_from_reports(reports: list[dict[str, Any]], timm_name: str, channels: int) -> list[dict[str, Any]]:
    members = []
    for report in reports:
        checkpoint = report.get("checkpoint_path")
        if checkpoint:
            members.append(
                {
                    "id": Path(checkpoint).stem,
                    "fold": int(report.get("fold", 0)),
                    "timm_name": timm_name,
                    "checkpoint_path": checkpoint,
                    "channels": channels,
                }
            )
    return members


def _stage_training(config: dict[str, Any], runtime: dict[str, Any]) -> dict[str, Any]:
    baseline = _evaluate_members(
        name="current_runtime_training_baseline",
        members=_members_from_runtime(runtime),
        data_cfg=config["data"],
        defaults=config["defaults"],
        threshold=float(runtime.get("threshold", 0.5)),
        calibration=runtime.get("calibration"),
    )
    candidates = []
    for variant in config.get("training_variants", []):
        reports = _train_variant(config, variant)
        members = _members_from_reports(reports, config["model"]["timm_name"], int(config["model"].get("channels", 6)))
        candidate = _evaluate_members(
            name=variant["id"],
            members=members,
            data_cfg=config["data"],
            defaults=config["defaults"],
            threshold=float(runtime.get("threshold", 0.5)),
            calibration=runtime.get("calibration"),
        )
        candidate["changed_factor"] = variant.get("changed_factor", variant["id"])
        candidate["training_variant"] = variant
        candidate["training_report_paths"] = [report.get("config_path", "") for report in reports]
        candidate["promotion_passed"], candidate["promotion_reason"] = _gate(
            candidate,
            baseline,
            calibration_stage=False,
            sensitivity_drop_tolerance=float(config["defaults"].get("sensitivity_drop_tolerance", 0.03)),
        )
        candidates.append(candidate)
        _write_stage_report(config, {"stage": "training_ablation", "baseline": baseline, "candidates": candidates, "best": _best(candidates) or {"status": "rejected_all"}})
    best = _best(candidates)
    return {"stage": "training_ablation", "baseline": baseline, "candidates": candidates, "best": best or {"status": "rejected_all"}}


def _stage_candidate_operating_point(config: dict[str, Any], runtime: dict[str, Any], variant_id: str) -> dict[str, Any]:
    variant = copy.deepcopy(_find_variant(config, variant_id))
    reports = _train_variant(config, variant)
    members = _members_from_reports(reports, config["model"]["timm_name"], int(config["model"].get("channels", 6)))
    baseline_members = _members_from_runtime(runtime)
    baseline_internal_rows, baseline_internal_scores = _collect_internal_predictions(baseline_members, config["data"], config["defaults"])
    baseline_external_rows, baseline_external_scores = _collect_external_predictions(baseline_members, config["data"], config["defaults"])
    baseline = _report_from_scores(
        name="current_runtime_for_candidate_rescue",
        threshold=float(runtime.get("threshold", 0.5)),
        calibration=runtime.get("calibration"),
        internal_rows=baseline_internal_rows,
        internal_scores=baseline_internal_scores,
        external_rows=baseline_external_rows,
        external_scores=baseline_external_scores,
        members=baseline_members,
    )
    internal_rows, internal_scores = _collect_internal_predictions(members, config["data"], config["defaults"])
    external_rows, external_scores = _collect_external_predictions(members, config["data"], config["defaults"])
    y_internal = [int(row["label"]) for row in internal_rows]
    platt = fit_platt(y_internal, internal_scores)
    candidates: list[dict[str, Any]] = []
    for calibration in [{"method": "identity"}, platt]:
        calibrated = apply_calibration(internal_scores, calibration)
        for mode in ["fixed", "youden", "best_f1", "high_sensitivity"]:
            threshold = _select_threshold(y_internal, calibrated, mode, float(runtime.get("threshold", 0.5)))
            candidate = _report_from_scores(
                name=f"{variant_id}_{calibration.get('method', 'identity')}_{mode}",
                threshold=threshold,
                calibration=calibration,
                internal_rows=internal_rows,
                internal_scores=internal_scores,
                external_rows=external_rows,
                external_scores=external_scores,
                members=members,
            )
            candidate["changed_factor"] = f"{variant.get('changed_factor', variant_id)}_operating_point_rescue"
            candidate["threshold_mode"] = mode
            candidate["source_variant_id"] = variant_id
            candidate["training_variant"] = variant
            candidate["training_report_paths"] = [report.get("config_path", "") for report in reports]
            candidate["promotion_passed"], candidate["promotion_reason"] = _gate(
                candidate,
                baseline,
                calibration_stage=True,
                sensitivity_drop_tolerance=float(config["defaults"].get("sensitivity_drop_tolerance", 0.03)),
            )
            candidates.append(candidate)
    best = _best(candidates)
    return {
        "stage": "candidate_operating_point",
        "baseline": baseline,
        "candidates": candidates,
        "best": best or {"status": "rejected_all"},
    }


def _stage_candidate_blend(config: dict[str, Any], runtime: dict[str, Any], variant_id: str) -> dict[str, Any]:
    variant = copy.deepcopy(_find_variant(config, variant_id))
    reports = _train_variant(config, variant)
    variant_members = _members_from_reports(reports, config["model"]["timm_name"], int(config["model"].get("channels", 6)))
    baseline_members = _members_from_runtime(runtime)
    blend_members = baseline_members + variant_members
    baseline_internal_rows, baseline_internal_scores = _collect_internal_predictions(baseline_members, config["data"], config["defaults"])
    baseline_external_rows, baseline_external_scores = _collect_external_predictions(baseline_members, config["data"], config["defaults"])
    baseline = _report_from_scores(
        name="current_runtime_for_candidate_blend",
        threshold=float(runtime.get("threshold", 0.5)),
        calibration=runtime.get("calibration"),
        internal_rows=baseline_internal_rows,
        internal_scores=baseline_internal_scores,
        external_rows=baseline_external_rows,
        external_scores=baseline_external_scores,
        members=baseline_members,
    )
    internal_rows = baseline_internal_rows
    external_rows = baseline_external_rows
    y_internal = [int(row["label"]) for row in internal_rows]
    candidates: list[dict[str, Any]] = []
    for variant_weight in [0.25, 0.4, 0.5, 0.6, 0.75]:
        baseline_weight = 1.0 - variant_weight
        weights = [baseline_weight / max(1, len(baseline_members)) for _ in baseline_members] + [
            variant_weight / max(1, len(variant_members)) for _ in variant_members
        ]
        internal_scores = _collect_weighted_predictions(blend_members, internal_rows, config["defaults"], weights)
        external_scores = _collect_weighted_predictions(blend_members, external_rows, config["defaults"], weights)
        platt = fit_platt(y_internal, internal_scores)
        for calibration in [{"method": "identity"}, platt]:
            calibrated = apply_calibration(internal_scores, calibration)
            for mode in ["fixed", "youden", "best_f1", "high_sensitivity"]:
                threshold = _select_threshold(y_internal, calibrated, mode, float(runtime.get("threshold", 0.5)))
                candidate = _report_from_scores(
                    name=f"{variant_id}_blend{variant_weight:.2f}_{calibration.get('method', 'identity')}_{mode}",
                    threshold=threshold,
                    calibration=calibration,
                    internal_rows=internal_rows,
                    internal_scores=internal_scores,
                    external_rows=external_rows,
                    external_scores=external_scores,
                    members=blend_members,
                )
                candidate["changed_factor"] = f"{variant.get('changed_factor', variant_id)}_blend_operating_point"
                candidate["threshold_mode"] = mode
                candidate["source_variant_id"] = variant_id
                candidate["blend_variant_weight"] = variant_weight
                candidate["member_weights"] = weights
                candidate["training_variant"] = variant
                candidate["training_report_paths"] = [report.get("config_path", "") for report in reports]
                candidate["promotion_passed"], candidate["promotion_reason"] = _gate(
                    candidate,
                    baseline,
                    calibration_stage=True,
                    sensitivity_drop_tolerance=float(config["defaults"].get("sensitivity_drop_tolerance", 0.03)),
                )
                candidates.append(candidate)
    best = _best(candidates)
    return {
        "stage": "candidate_blend",
        "baseline": baseline,
        "candidates": candidates,
        "best": best or {"status": "rejected_all"},
    }


def _stage_formalization_5fold(config: dict[str, Any], runtime: dict[str, Any], variant_id: str) -> dict[str, Any]:
    variant = copy.deepcopy(_find_variant(config, variant_id))
    baseline = _evaluate_members(
        name="current_runtime_5fold_formalization_baseline",
        members=_members_from_runtime(runtime),
        data_cfg=config["data"],
        defaults=config["defaults"],
        threshold=float(runtime.get("threshold", 0.5)),
        calibration=runtime.get("calibration"),
    )
    reports = _train_variant(config, variant)
    members = _members_from_reports(reports, config["model"]["timm_name"], int(config["model"].get("channels", 6)))
    candidate = _evaluate_members(
        name=f"{variant['id']}_5fold",
        members=members,
        data_cfg=config["data"],
        defaults=config["defaults"],
        threshold=float(runtime.get("threshold", 0.5)),
        calibration=runtime.get("calibration"),
    )
    candidate["changed_factor"] = "5fold_formalization_best_recipe"
    candidate["training_variant"] = variant
    candidate["training_report_paths"] = [report.get("config_path", "") for report in reports]
    candidate["promotion_passed"], candidate["promotion_reason"] = _gate(
        candidate,
        baseline,
        calibration_stage=False,
        sensitivity_drop_tolerance=float(config["defaults"].get("sensitivity_drop_tolerance", 0.03)),
    )
    return {
        "stage": "formalization_5fold",
        "baseline": baseline,
        "candidates": [candidate],
        "best": candidate if candidate.get("promotion_passed") else {"status": "rejected_all"},
    }


def _runtime_from_best(runtime: dict[str, Any], stage: dict[str, Any], version_suffix: str) -> dict[str, Any]:
    best = stage.get("best", {})
    if not best or best.get("status") == "rejected_all":
        return runtime
    updated = copy.deepcopy(runtime)
    updated["model_version"] = f"roi-2p5d-convnext-small-segmask-{version_suffix}"
    updated["threshold"] = float(best.get("threshold", updated.get("threshold", 0.5)))
    updated["threshold_source"] = f"{stage['stage']}:{best.get('id')}"
    calibration = best.get("calibration")
    if calibration and calibration.get("method") != "identity":
        updated["calibration"] = calibration
    if best.get("members"):
        updated["model_members"] = best["members"]
        updated["member_weight_source"] = stage["stage"]
        if best.get("member_weights"):
            updated["member_weights"] = best["member_weights"]
        else:
            updated["member_weights"] = [1.0 / len(best["members"]) for _ in best["members"]]
    if best.get("training_variant"):
        updated["training_context"] = {
            "stage": stage["stage"],
            "variant_id": best["training_variant"].get("id"),
            "training": copy.deepcopy(best["training_variant"].get("training", {})),
        }
    return updated


def _rows(stages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows = []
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
                    "lidc_auc": _metric(candidate, "internal_lidc", "auc"),
                    "lidc_auc_delta": _delta(candidate, baseline, "internal_lidc", "auc"),
                    "lidc_f1": _metric(candidate, "internal_lidc", "f1"),
                    "lidc_f1_delta": _delta(candidate, baseline, "internal_lidc", "f1"),
                    "lndb_auc": _metric(candidate, "external_lndb", "auc"),
                    "lndb_auc_delta": _delta(candidate, baseline, "external_lndb", "auc"),
                    "lndb_f1": _metric(candidate, "external_lndb", "f1"),
                    "lndb_f1_delta": _delta(candidate, baseline, "external_lndb", "f1"),
                    "lndb_sensitivity": _metric(candidate, "external_lndb", "sensitivity"),
                    "lndb_sensitivity_delta": _delta(candidate, baseline, "external_lndb", "sensitivity"),
                    "lndb_specificity": _metric(candidate, "external_lndb", "specificity"),
                    "lndb_specificity_delta": _delta(candidate, baseline, "external_lndb", "specificity"),
                    "internal_brier_delta": None
                    if _cal_metric(candidate, "internal_calibration", "brier") is None
                    else _cal_metric(candidate, "internal_calibration", "brier") - (_cal_metric(baseline, "internal_calibration", "brier") or 0.0),
                    "internal_nll_delta": None
                    if _cal_metric(candidate, "internal_calibration", "nll") is None
                    else _cal_metric(candidate, "internal_calibration", "nll") - (_cal_metric(baseline, "internal_calibration", "nll") or 0.0),
                    "decision": "merged" if merged else "passed_not_selected" if passed_not_selected else "dropped",
                    "reason": candidate.get("promotion_reason"),
                    "runtime_effect": "updates_runtime" if merged else "report_only",
                }
            )
    return rows


def _write_stage_report(config: dict[str, Any], stage: dict[str, Any]) -> None:
    path = Path(config["experiment"]["output_dir"]) / f"{stage['stage']}_summary.json"
    write_json(path, stage)


def _write_summary(config: dict[str, Any], stages: list[dict[str, Any]], runtime: dict[str, Any], config_path: str | Path) -> dict[str, Any]:
    rows = _rows(stages)
    promoted_runtime_path = Path(config["experiment"]["output_dir"]) / "promoted_runtime.yml"
    _write_runtime_yaml(promoted_runtime_path, runtime)
    summary = {
        "config_path": str(config_path),
        "boundary": config["experiment"].get("boundary", ""),
        "stages": stages,
        "summary_rows": rows,
        "promoted_runtime": runtime,
        "promoted_runtime_path": str(promoted_runtime_path).replace("\\", "/"),
        "runtime_config_path": config["experiment"]["runtime_config"],
    }
    outputs = config["experiment"]
    write_json(outputs["summary_json"], summary)
    write_csv(outputs["summary_csv"], rows, list(rows[0].keys()) if rows else ["stage", "candidate"])
    table = [
        "| Stage | Candidate | Factor | LIDC dAUC | LDNb dAUC | LDNb dF1 | LDNb dSens | LDNb dSpec | Decision | Reason | Runtime |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | --- | --- | --- |",
    ]
    for row in rows:
        table.append(
            "| "
            + " | ".join(
                [
                    str(row["stage"]),
                    str(row["candidate"]),
                    str(row["changed_factor"]),
                    _fmt(row["lidc_auc_delta"]),
                    _fmt(row["lndb_auc_delta"]),
                    _fmt(row["lndb_f1_delta"]),
                    _fmt(row["lndb_sensitivity_delta"]),
                    _fmt(row["lndb_specificity_delta"]),
                    str(row["decision"]),
                    str(row["reason"]),
                    str(row["runtime_effect"]),
                ]
            )
            + " |"
        )
    write_markdown(
        outputs["summary_md"],
        "6-Channel Mainline Optimization Summary",
        {
            "Boundary": config["experiment"].get("boundary", ""),
            "Merge And Drop Summary": "\n".join(table),
            "Promoted Runtime": f"```json\n{json.dumps(runtime, ensure_ascii=False, indent=2)}\n```",
        },
    )
    return summary


def _write_runtime_yaml(path: str | Path, runtime: dict[str, Any]) -> Path:
    import yaml

    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(yaml.safe_dump({"runtime": runtime}, sort_keys=False, allow_unicode=True), encoding="utf-8")
    return p


def promote_runtime(summary: dict[str, Any]) -> Path:
    import yaml

    runtime_config_path = summary["runtime_config_path"]
    payload = load_yaml(runtime_config_path)
    payload["runtime"] = summary["promoted_runtime"]
    p = Path(runtime_config_path)
    p.write_text(yaml.safe_dump(payload, sort_keys=False, allow_unicode=True), encoding="utf-8")
    return p


def run(
    config_path: str | Path,
    *,
    stage_only: str | None = None,
    stop_after_stage: str | None = None,
    training_variant_ids: list[str] | None = None,
    folds_override: list[int] | None = None,
    formalize_variant_id: str | None = None,
    operating_baseline_preop: bool = False,
    rescue_variant_id: str | None = None,
) -> dict[str, Any]:
    config = load_yaml(config_path)
    if folds_override is not None:
        config.setdefault("data", {})["folds"] = folds_override
    if training_variant_ids:
        selected = [variant for variant in config.get("training_variants", []) if str(variant.get("id")) in training_variant_ids]
        if not selected:
            raise ValueError(f"No training variants matched: {training_variant_ids}")
        config["training_variants"] = selected
    runtime = load_yaml(config["experiment"]["runtime_config"])["runtime"]
    stages = []
    if stage_only in {None, "operating_point"}:
        operating_runtime = copy.deepcopy(runtime)
        if operating_baseline_preop:
            operating_runtime["model_version"] = "roi-2p5d-convnext-small-segmask-fold0-demo-v1"
            operating_runtime["threshold"] = 0.4
            operating_runtime["threshold_source"] = "segmask_fold0_candidate_reuses_v6_operating_threshold"
            operating_runtime["calibration"] = {
                "method": "identity",
                "status": "disabled_for_fold0_segmask_demo_candidate",
            }
            operating_runtime["member_weight_source"] = "single_fold0_segmask_ablation"
        stage = _stage_threshold(config, operating_runtime)
        stages.append(stage)
        _write_stage_report(config, stage)
        runtime = _runtime_from_best(operating_runtime, stage, "mainline-op")
        if stage_only == "operating_point" or stop_after_stage == "operating_point":
            return _write_summary(config, stages, runtime, config_path)
    if stage_only in {None, "training_ablation"}:
        stage = _stage_training(config, runtime)
        stages.append(stage)
        _write_stage_report(config, stage)
        runtime = _runtime_from_best(runtime, stage, "mainline-trained")
    if stage_only == "candidate_operating_point" or (stage_only is None and rescue_variant_id):
        if not rescue_variant_id:
            raise ValueError("candidate_operating_point requires --rescue-variant")
        stage = _stage_candidate_operating_point(config, runtime, rescue_variant_id)
        stages.append(stage)
        _write_stage_report(config, stage)
        runtime = _runtime_from_best(runtime, stage, f"mainline-{rescue_variant_id}-op")
    if stage_only == "candidate_blend":
        if not rescue_variant_id:
            raise ValueError("candidate_blend requires --rescue-variant")
        stage = _stage_candidate_blend(config, runtime, rescue_variant_id)
        stages.append(stage)
        _write_stage_report(config, stage)
        runtime = _runtime_from_best(runtime, stage, f"mainline-{rescue_variant_id}-blend")
    if stage_only == "formalization_5fold" or (stage_only is None and formalize_variant_id):
        variant_id = formalize_variant_id
        if variant_id is None:
            variant_id = runtime.get("training_context", {}).get("variant_id")
        if not variant_id:
            raise ValueError("formalization_5fold requires --formalize-variant or a promoted runtime training_context.variant_id")
        stage = _stage_formalization_5fold(config, runtime, str(variant_id))
        stages.append(stage)
        _write_stage_report(config, stage)
        runtime = _runtime_from_best(runtime, stage, "mainline-5fold")
    return _write_summary(config, stages, runtime, config_path)


def main() -> int:
    parser = argparse.ArgumentParser(description="Sequentially optimize the 6-channel project mainline and record merge/drop decisions.")
    parser.add_argument("--config", default="configs/experiments/segmask_mainline_optimization.yml")
    parser.add_argument("--stage-only", choices=["operating_point", "training_ablation", "candidate_operating_point", "candidate_blend", "formalization_5fold"], default=None)
    parser.add_argument("--stop-after-stage", choices=["operating_point"], default=None)
    parser.add_argument("--training-variant", action="append", default=None, help="Limit training ablation to one or more variant ids.")
    parser.add_argument("--rescue-variant", default=None, help="Existing training variant id to rescue with threshold/calibration only.")
    parser.add_argument("--formalize-variant", default=None, help="Training variant id to formalize as a full 5-fold run.")
    parser.add_argument(
        "--operating-baseline-preop",
        action="store_true",
        help="Evaluate operating-point optimization against the pre-merge 0.4 identity baseline.",
    )
    parser.add_argument("--folds", default=None, help="Comma-separated fold list override, for example 0 or 0,1,2,3,4.")
    parser.add_argument("--promote-runtime", action="store_true", help="Overwrite configs/inference/demo.yml with the promoted runtime from passing candidates.")
    args = parser.parse_args()
    folds_override = None
    if args.folds:
        folds_override = [int(item) for item in args.folds.split(",") if item.strip()]
    summary = run(
        args.config,
        stage_only=args.stage_only,
        stop_after_stage=args.stop_after_stage,
        training_variant_ids=args.training_variant,
        folds_override=folds_override,
        formalize_variant_id=args.formalize_variant,
        operating_baseline_preop=args.operating_baseline_preop,
        rescue_variant_id=args.rescue_variant,
    )
    promoted_path = promote_runtime(summary) if args.promote_runtime else None
    print(
        json.dumps(
            {
                "summary_json": load_yaml(args.config)["experiment"]["summary_json"],
                "promoted_runtime_path": summary["promoted_runtime_path"],
                "runtime_config_updated": str(promoted_path) if promoted_path else None,
                "rows": summary["summary_rows"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
