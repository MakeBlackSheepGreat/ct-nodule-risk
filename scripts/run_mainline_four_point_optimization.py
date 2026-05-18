from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.evaluate_convnext_small_ablation_lidc_lndb import (  # noqa: E402
    _apply_view,
    _external_rows,
    _lidc_rows,
    _load_checkpoint_model,
    _metrics_block,
)
from src.metrics.calibration import apply_calibration, calibration_metrics  # noqa: E402
from src.models.fusion import fit_logit_stack, fuse_member_scores  # noqa: E402
from src.preprocess.mask_postprocess import postprocess_mask_channel  # noqa: E402
from src.reports.writers import write_csv, write_json, write_markdown  # noqa: E402
from src.utils.config import load_yaml  # noqa: E402


def _read_csv(path: str | Path) -> list[dict[str, Any]]:
    with Path(path).open("r", newline="", encoding="utf-8") as f:
        return [dict(row) for row in csv.DictReader(f)]


def _fmt(value: Any) -> str:
    if value is None or value == "":
        return "n/a"
    if isinstance(value, float):
        return f"{value:.4f}"
    return str(value)


def _metric(report: dict[str, Any], block: str, metric: str) -> float | None:
    value = report.get(block, {}).get("metrics", {}).get(metric)
    return None if value is None else float(value)


def _cal_metric(report: dict[str, Any], block: str, metric: str) -> float | None:
    value = report.get(block, {}).get(metric)
    return None if value is None else float(value)


def _delta(candidate: dict[str, Any], baseline: dict[str, Any], block: str, metric: str) -> float | None:
    c = _metric(candidate, block, metric)
    b = _metric(baseline, block, metric)
    return None if c is None or b is None else c - b


def _members_from_runtime(runtime: dict[str, Any]) -> list[dict[str, Any]]:
    return list(runtime.get("model_members") or [])


def _safe_name(value: str) -> str:
    return "".join(ch if ch.isalnum() or ch in {"-", "_", "."} else "_" for ch in value)


def _rows_fingerprint(rows: list[dict[str, Any]], variant: dict[str, Any]) -> str:
    h = hashlib.sha256()
    h.update(json.dumps(variant, sort_keys=True, ensure_ascii=False).encode("utf-8"))
    for row in rows:
        h.update(str(row.get("sample_id") or row.get("nodule_id") or row.get("input_path")).encode("utf-8"))
        h.update(str(row.get("input_path", "")).encode("utf-8"))
    return h.hexdigest()[:16]


def _load_mask_source(npz_path: str | Path, image: np.ndarray) -> np.ndarray:
    with np.load(npz_path, allow_pickle=False) as data:
        for key in ["predicted_mask_probability", "mask_probability", "mask", "predicted_mask"]:
            if key in data.files:
                return np.asarray(data[key], dtype=np.float32)
    if image.ndim >= 3:
        return np.asarray(image[-1], dtype=np.float32)
    return np.asarray(image, dtype=np.float32)


def _load_image(path: str | Path, channels: int, mask_variant: dict[str, Any] | None = None) -> np.ndarray:
    with np.load(path, allow_pickle=False) as data:
        image = np.asarray(data["image"], dtype=np.float32)
    if image.ndim == 2:
        image = image[None, :, :]
    variant = mask_variant or {}
    if variant:
        base_channels = int(variant.get("base_channels", channels - 1 if channels > 1 else channels))
        if image.shape[0] >= channels:
            stack = image[: base_channels].astype(np.float32)
            mask_source = _load_mask_source(path, image)
        else:
            stack = image[:base_channels].astype(np.float32)
            if stack.shape[0] < base_channels:
                stack = np.concatenate([stack, np.repeat(stack[-1:], base_channels - stack.shape[0], axis=0)], axis=0)
            mask_source = _load_mask_source(path, image)
        processed, _ = postprocess_mask_channel(mask_source, variant)
        image = np.concatenate([stack, processed[None, :, :]], axis=0).astype(np.float32)
    if image.shape[0] < channels:
        image = np.concatenate([image, np.repeat(image[-1:], channels - image.shape[0], axis=0)], axis=0)
    elif image.shape[0] > channels:
        start = max(0, (image.shape[0] - channels) // 2)
        image = image[start : start + channels]
    return image.astype(np.float32)


def _predict_member_cached(
    member: dict[str, Any],
    rows: list[dict[str, Any]],
    views: list[dict[str, Any]],
    batch_size: int,
    device: str,
    cache_dir: Path,
    dataset_id: str,
    variant: dict[str, Any] | None = None,
) -> list[float]:
    cache_dir.mkdir(parents=True, exist_ok=True)
    fingerprint = _rows_fingerprint(rows, variant or {})
    cache_path = cache_dir / f"{_safe_name(dataset_id)}__{_safe_name(str(member.get('id') or Path(member['checkpoint_path']).stem))}__{fingerprint}.npy"
    if cache_path.exists():
        scores = np.load(cache_path).astype(np.float64).tolist()
        if len(scores) == len(rows):
            return [float(item) for item in scores]

    import torch

    model, channels, _ = _load_checkpoint_model(member, device)
    scores: list[float] = []
    for start in range(0, len(rows), batch_size):
        chunk = rows[start : start + batch_size]
        images = np.stack([_load_image(row["input_path"], channels, variant) for row in chunk], axis=0)
        tensor = torch.from_numpy(images).to(device)
        view_scores = []
        with torch.no_grad():
            for view in views:
                logits = model(_apply_view(tensor, view))
                probabilities = torch.softmax(logits, dim=1)[:, 1]
                view_scores.append(probabilities.detach().cpu().numpy())
        scores.extend(np.mean(np.stack(view_scores, axis=0), axis=0).tolist())
    np.save(cache_path, np.asarray(scores, dtype=np.float32))
    return [float(item) for item in scores]


def _collect_matrix(
    members: list[dict[str, Any]],
    rows: list[dict[str, Any]],
    defaults: dict[str, Any],
    cache_dir: Path,
    dataset_id: str,
    variant: dict[str, Any] | None = None,
) -> np.ndarray:
    import torch

    usable = [member for member in members if Path(member.get("checkpoint_path", "")).exists()]
    if not rows or not usable:
        return np.empty((len(rows), 0), dtype=np.float64)
    device_policy = str(defaults.get("device_policy", "auto"))
    device = "cuda" if device_policy == "auto" and torch.cuda.is_available() else "cpu"
    if device_policy in {"cpu", "cuda"}:
        device = device_policy
    views = defaults.get("tta_views") or [{"name": "identity", "crop_pct": 1.0}]
    batch_size = int(defaults.get("batch_size", 16))
    by_member = [
        _predict_member_cached(member, rows, views, batch_size, device, cache_dir, dataset_id, variant)
        for member in usable
    ]
    return np.asarray(by_member, dtype=np.float64).T


def _fuse_matrix(scores: np.ndarray, runtime: dict[str, Any], fusion: dict[str, Any] | None = None) -> list[float]:
    if scores.size == 0 or scores.shape[1] == 0:
        return []
    cfg = fusion if fusion is not None else runtime.get("fusion")
    weights = runtime.get("member_weights")
    return [fuse_member_scores(row, cfg, weights) for row in scores]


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
    report = {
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
        report.update(extra)
    return report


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
        if c_brier is None or b_brier is None or c_nll is None or b_nll is None:
            return False, "calibration_metric_missing"
        if c_brier > b_brier and c_nll > b_nll:
            return False, "calibration_metric_not_improved"
    return True, "passed"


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


def _stage_rows(config: dict[str, Any], runtime: dict[str, Any], defaults: dict[str, Any]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    members = _members_from_runtime(runtime)
    member_folds = {str(member.get("fold", "")) for member in members}
    internal_rows: list[dict[str, Any]] = []
    for fold in [str(item) for item in config["data"].get("folds", [0, 1, 2, 3, 4])]:
        if member_folds and fold not in member_folds:
            continue
        internal_rows.extend(_lidc_rows(config["data"]["lidc_roi_dataset_csv"], fold))
    external_rows = _external_rows(config["data"].get("lndb_labeled_roi_metadata_csv", ""))
    return internal_rows, external_rows


def _evaluate_runtime_variant(
    *,
    name: str,
    config: dict[str, Any],
    runtime: dict[str, Any],
    defaults: dict[str, Any],
    cache_dir: Path,
    variant: dict[str, Any] | None = None,
    fusion: dict[str, Any] | None = None,
    calibration: dict[str, Any] | None = None,
    stage_id: str = "baseline",
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    internal_rows, external_rows = _stage_rows(config, runtime, defaults)
    members = _members_from_runtime(runtime)
    internal_matrix = _collect_matrix(members, internal_rows, defaults, cache_dir, f"{stage_id}_lidc", variant)
    external_matrix = _collect_matrix(members, external_rows, defaults, cache_dir, f"{stage_id}_lndb", variant)
    internal_scores = _fuse_matrix(internal_matrix, runtime, fusion)
    external_scores = _fuse_matrix(external_matrix, runtime, fusion)
    return _runtime_report_from_scores(
        name=name,
        threshold=float(runtime.get("threshold", 0.5)),
        calibration=runtime.get("calibration") if calibration is None else calibration,
        internal_rows=internal_rows,
        internal_scores=internal_scores,
        external_rows=external_rows,
        external_scores=external_scores,
        members=members,
        extra=extra,
    )


def _quality_counts(rows: list[dict[str, Any]], variant: dict[str, Any]) -> dict[str, Any]:
    counts = {"sample_count": 0, "invalid_count": 0, "zero_action_count": 0, "largest_component_action_count": 0}
    for row in rows:
        path = Path(row["input_path"])
        if not path.exists():
            continue
        with np.load(path, allow_pickle=False) as data:
            image = np.asarray(data["image"], dtype=np.float32)
        if image.ndim < 3:
            continue
        _processed, summary = postprocess_mask_channel(_load_mask_source(path, image), variant)
        counts["sample_count"] += 1
        if not summary["before"]["valid"]:
            counts["invalid_count"] += 1
        if summary["action"] == "zero_invalid_mask":
            counts["zero_action_count"] += 1
        if summary["action"] == "largest_component_invalid_mask":
            counts["largest_component_action_count"] += 1
    return counts


def _stage_quality_gate(config: dict[str, Any], runtime: dict[str, Any], defaults: dict[str, Any]) -> dict[str, Any]:
    cache_dir = Path(config["experiment"]["output_dir"]) / "prediction_cache" / "quality_gate"
    baseline = _evaluate_runtime_variant(
        name="current_runtime_mask_channel",
        config=config,
        runtime=runtime,
        defaults=defaults,
        cache_dir=cache_dir,
        stage_id="quality_baseline",
    )
    internal_rows, external_rows = _stage_rows(config, runtime, defaults)
    qcfg = config.get("mask_quality", {})
    candidates: list[dict[str, Any]] = []
    for policy in qcfg.get("policies", ["zero_invalid_mask", "largest_component_invalid_mask"]):
        variant = {
            "enabled": True,
            "base_channels": int(defaults.get("base_channels", 5)),
            "threshold": 0.5,
            "min_area_px": int(qcfg.get("min_area_px", 32)),
            "max_area_px": int(qcfg.get("max_area_px", 1800)),
            "min_lcc_ratio": float(qcfg.get("min_lcc_ratio", 0.90)),
            "invalid_policy": str(policy),
            "largest_component_only": False,
        }
        candidate = _evaluate_runtime_variant(
            name=f"mask_quality_{policy}",
            config=config,
            runtime=runtime,
            defaults=defaults,
            cache_dir=cache_dir,
            variant=variant,
            stage_id=f"quality_{policy}",
            extra={
                "changed_factor": "mask_quality_gate_only",
                "mask_channel_postprocess": variant,
                "quality_counts": {
                    "internal_lidc": _quality_counts(internal_rows, variant),
                    "external_lndb": _quality_counts(external_rows, variant),
                },
            },
        )
        candidate["promotion_passed"], candidate["promotion_reason"] = _gate(
            candidate,
            baseline,
            calibration_stage=False,
            sensitivity_drop_tolerance=float(defaults.get("sensitivity_drop_tolerance", 0.03)),
        )
        candidates.append(candidate)
    return {"stage": "quality_gate", "baseline": baseline, "candidates": candidates, "best": _best(candidates) or {"status": "rejected_all"}}


def _stage_mask_threshold_lcc(config: dict[str, Any], runtime: dict[str, Any], defaults: dict[str, Any]) -> dict[str, Any]:
    cache_dir = Path(config["experiment"]["output_dir"]) / "prediction_cache" / "mask_threshold_lcc"
    baseline = _evaluate_runtime_variant(
        name="current_runtime_segmenter_threshold",
        config=config,
        runtime=runtime,
        defaults=defaults,
        cache_dir=cache_dir,
        stage_id="threshold_baseline",
    )
    candidates: list[dict[str, Any]] = []
    tcfg = config.get("mask_threshold_lcc", {})
    for threshold in tcfg.get("thresholds", [0.5]):
        variant = {
            "enabled": True,
            "base_channels": int(defaults.get("base_channels", 5)),
            "threshold": float(threshold),
            "min_area_px": int(config.get("mask_quality", {}).get("min_area_px", 32)),
            "max_area_px": int(config.get("mask_quality", {}).get("max_area_px", 1800)),
            "min_lcc_ratio": float(config.get("mask_quality", {}).get("min_lcc_ratio", 0.90)),
            "invalid_policy": "keep",
            "largest_component_only": bool(tcfg.get("largest_component_only", True)),
        }
        candidate = _evaluate_runtime_variant(
            name=f"mask_threshold_{float(threshold):.2f}_lcc",
            config=config,
            runtime=runtime,
            defaults=defaults,
            cache_dir=cache_dir,
            variant=variant,
            stage_id=f"threshold_{float(threshold):.2f}",
            extra={
                "changed_factor": "mask_threshold_and_largest_component_only",
                "segmenter_threshold": float(threshold),
                "mask_channel_postprocess": variant,
            },
        )
        candidate["promotion_passed"], candidate["promotion_reason"] = _gate(
            candidate,
            baseline,
            calibration_stage=False,
            sensitivity_drop_tolerance=float(defaults.get("sensitivity_drop_tolerance", 0.03)),
        )
        candidates.append(candidate)
    return {"stage": "mask_threshold_lcc", "baseline": baseline, "candidates": candidates, "best": _best(candidates) or {"status": "rejected_all"}}


def _meta_fold_indices(rows: list[dict[str, Any]], n_splits: int = 5) -> list[tuple[np.ndarray, np.ndarray]]:
    from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

    y = np.asarray([int(row["label"]) for row in rows], dtype=np.int64)
    groups = np.asarray([row.get("patient_id") or row.get("case_id") or str(index) for index, row in enumerate(rows)])
    class_min = int(np.bincount(y, minlength=2).min()) if len(y) else 0
    splits = max(2, min(int(n_splits), len(set(groups)), class_min))
    if splits < 2:
        raise ValueError("Not enough internal rows for meta-fold stacking.")
    try:
        splitter = StratifiedGroupKFold(n_splits=splits, shuffle=True, random_state=42)
        return [(train, val) for train, val in splitter.split(np.zeros(len(rows)), y, groups)]
    except Exception:
        splitter = StratifiedKFold(n_splits=splits, shuffle=True, random_state=42)
        return [(train, val) for train, val in splitter.split(np.zeros(len(rows)), y)]


def _stage_logit_fusion(config: dict[str, Any], runtime: dict[str, Any], defaults: dict[str, Any]) -> dict[str, Any]:
    cache_dir = Path(config["experiment"]["output_dir"]) / "prediction_cache" / "logit_fusion"
    internal_rows, external_rows = _stage_rows(config, runtime, defaults)
    members = _members_from_runtime(runtime)
    internal_matrix = _collect_matrix(members, internal_rows, defaults, cache_dir, "fusion_lidc")
    external_matrix = _collect_matrix(members, external_rows, defaults, cache_dir, "fusion_lndb")
    baseline_scores = _fuse_matrix(internal_matrix, runtime, runtime.get("fusion"))
    external_baseline_scores = _fuse_matrix(external_matrix, runtime, runtime.get("fusion"))
    baseline = _runtime_report_from_scores(
        name="current_probability_average_fusion",
        threshold=float(runtime.get("threshold", 0.5)),
        calibration=runtime.get("calibration"),
        internal_rows=internal_rows,
        internal_scores=baseline_scores,
        external_rows=external_rows,
        external_scores=external_baseline_scores,
        members=members,
        extra={"changed_factor": "none_baseline"},
    )
    candidates: list[dict[str, Any]] = []
    logit_avg = {"method": "logit_average", "member_weights": runtime.get("member_weights"), "status": "candidate_lidc_only"}
    candidate = _runtime_report_from_scores(
        name="logit_average",
        threshold=float(runtime.get("threshold", 0.5)),
        calibration=runtime.get("calibration"),
        internal_rows=internal_rows,
        internal_scores=[fuse_member_scores(row, logit_avg, runtime.get("member_weights")) for row in internal_matrix],
        external_rows=external_rows,
        external_scores=[fuse_member_scores(row, logit_avg, runtime.get("member_weights")) for row in external_matrix],
        members=members,
        extra={"changed_factor": "fusion_logit_average_only", "fusion": logit_avg},
    )
    candidate["promotion_passed"], candidate["promotion_reason"] = _gate(
        candidate,
        baseline,
        calibration_stage=True,
        sensitivity_drop_tolerance=float(defaults.get("sensitivity_drop_tolerance", 0.03)),
    )
    candidates.append(candidate)

    if internal_matrix.shape[1] >= 2:
        y_internal = [int(row["label"]) for row in internal_rows]
        try:
            oof = np.zeros(internal_matrix.shape[0], dtype=np.float64)
            for train_idx, val_idx in _meta_fold_indices(internal_rows):
                fitted = fit_logit_stack(
                    [y_internal[index] for index in train_idx],
                    internal_matrix[train_idx],
                    l2_c=float(config.get("fusion", {}).get("stacking_l2_c", 1.0)),
                    random_state=int(config.get("fusion", {}).get("random_state", 42)),
                )
                oof[val_idx] = [
                    fuse_member_scores(row, fitted, runtime.get("member_weights")) for row in internal_matrix[val_idx]
                ]
            fitted_full = fit_logit_stack(
                y_internal,
                internal_matrix,
                l2_c=float(config.get("fusion", {}).get("stacking_l2_c", 1.0)),
                random_state=int(config.get("fusion", {}).get("random_state", 42)),
            )
            external_scores = [fuse_member_scores(row, fitted_full, runtime.get("member_weights")) for row in external_matrix]
            stack_candidate = _runtime_report_from_scores(
                name="logit_stack_l2",
                threshold=float(runtime.get("threshold", 0.5)),
                calibration={"method": "identity", "status": "stacking_output_probability"},
                internal_rows=internal_rows,
                internal_scores=oof.tolist(),
                external_rows=external_rows,
                external_scores=external_scores,
                members=members,
                extra={
                    "changed_factor": "fusion_logit_stack_l2_only",
                    "fusion": fitted_full,
                    "internal_prediction_source": "meta_fold_cross_fit",
                },
            )
            stack_candidate["promotion_passed"], stack_candidate["promotion_reason"] = _gate(
                stack_candidate,
                baseline,
                calibration_stage=True,
                sensitivity_drop_tolerance=float(defaults.get("sensitivity_drop_tolerance", 0.03)),
            )
        except Exception as exc:
            stack_candidate = {
                "id": "logit_stack_l2",
                "status": "blocked",
                "changed_factor": "fusion_logit_stack_l2_only",
                "promotion_passed": False,
                "promotion_reason": f"stacking_failed:{exc}",
            }
        candidates.append(stack_candidate)
    else:
        candidates.append(
            {
                "id": "logit_stack_l2",
                "status": "blocked",
                "changed_factor": "fusion_logit_stack_l2_only",
                "promotion_passed": False,
                "promotion_reason": "requires_at_least_two_members",
            }
        )
    return {"stage": "logit_fusion", "baseline": baseline, "candidates": candidates, "best": _best(candidates) or {"status": "rejected_all"}}


def _compatible_soup_members(runtime: dict[str, Any], soup_cfg: dict[str, Any]) -> list[Path]:
    try:
        import torch
    except Exception as exc:
        raise RuntimeError("torch is required for seed soup") from exc
    expected_timm = str((runtime.get("model_members") or [{}])[0].get("timm_name", "convnext_small.fb_in1k"))
    expected_channels = int(runtime.get("input_channels", 6))
    paths = sorted(Path().glob(str(soup_cfg.get("checkpoint_glob", "artifacts/checkpoints/roi-convnext-small-segmask_*_fold0.pt"))))
    compatible: list[Path] = []
    reference_shapes: dict[str, tuple[int, ...]] | None = None
    for path in paths:
        state = torch.load(path, map_location="cpu")
        if not isinstance(state, dict):
            continue
        if int(state.get("channels", expected_channels)) != expected_channels:
            continue
        if str(state.get("timm_model_name", expected_timm)) != expected_timm:
            continue
        state_dict = state.get("state_dict")
        if not isinstance(state_dict, dict):
            continue
        shapes = {key: tuple(value.shape) for key, value in state_dict.items()}
        if reference_shapes is None:
            reference_shapes = shapes
        if shapes == reference_shapes:
            compatible.append(path)
    return compatible[: int(soup_cfg.get("max_members", 5))]


def _write_soup_checkpoint(runtime: dict[str, Any], soup_cfg: dict[str, Any], paths: list[Path]) -> Path:
    import torch

    if len(paths) < 2:
        raise ValueError("seed soup requires at least two compatible checkpoints")
    states = [torch.load(path, map_location="cpu") for path in paths]
    state_dicts = [state["state_dict"] for state in states]
    averaged = {}
    for key in state_dicts[0]:
        tensors = [state_dict[key].to(dtype=torch.float32) for state_dict in state_dicts]
        averaged[key] = torch.stack(tensors, dim=0).mean(dim=0)
    output = Path(soup_cfg.get("output_checkpoint", "artifacts/checkpoints/roi-convnext-small-segmask_seed_soup_fold0.pt"))
    output.parent.mkdir(parents=True, exist_ok=True)
    payload = dict(states[0])
    payload["state_dict"] = averaged
    payload["soup_members"] = [str(path).replace("\\", "/") for path in paths]
    payload["soup_method"] = "uniform_weight_average"
    torch.save(payload, output)
    return output


def _stage_seed_soup(config: dict[str, Any], runtime: dict[str, Any], defaults: dict[str, Any]) -> dict[str, Any]:
    cache_dir = Path(config["experiment"]["output_dir"]) / "prediction_cache" / "seed_soup"
    baseline = _evaluate_runtime_variant(
        name="current_runtime_members",
        config=config,
        runtime=runtime,
        defaults=defaults,
        cache_dir=cache_dir,
        stage_id="soup_baseline",
    )
    soup_cfg = config.get("seed_soup", {})
    try:
        compatible = _compatible_soup_members(runtime, soup_cfg)
        soup_path = _write_soup_checkpoint(runtime, soup_cfg, compatible)
        soup_member = {
            "id": Path(soup_path).stem,
            "fold": int((_members_from_runtime(runtime) or [{"fold": 0}])[0].get("fold", 0)),
            "timm_name": str((_members_from_runtime(runtime) or [{"timm_name": defaults.get("timm_name", "convnext_small.fb_in1k")}])[0].get("timm_name")),
            "checkpoint_path": str(soup_path).replace("\\", "/"),
            "channels": int(defaults.get("channels", 6)),
        }
        soup_runtime = dict(runtime)
        soup_runtime["model_members"] = [soup_member]
        soup_runtime["member_weights"] = [1.0]
        soup_runtime["fusion"] = {"method": "probability_average", "status": "seed_soup_single_member"}
        candidate = _evaluate_runtime_variant(
            name="uniform_seed_soup",
            config=config,
            runtime=soup_runtime,
            defaults=defaults,
            cache_dir=cache_dir,
            stage_id="uniform_seed_soup",
            extra={
                "changed_factor": "seed_soup_weight_average_only",
                "soup_members": [str(path).replace("\\", "/") for path in compatible],
                "soup_checkpoint": str(soup_path).replace("\\", "/"),
            },
        )
        candidate["promotion_passed"], candidate["promotion_reason"] = _gate(
            candidate,
            baseline,
            calibration_stage=False,
            sensitivity_drop_tolerance=float(defaults.get("sensitivity_drop_tolerance", 0.03)),
        )
    except Exception as exc:
        candidate = {
            "id": "uniform_seed_soup",
            "status": "blocked",
            "changed_factor": "seed_soup_weight_average_only",
            "promotion_passed": False,
            "promotion_reason": f"seed_soup_failed:{exc}",
        }
    return {"stage": "seed_soup", "baseline": baseline, "candidates": [candidate], "best": candidate if candidate.get("promotion_passed") else {"status": "rejected_all"}}


def _apply_best_to_runtime(runtime: dict[str, Any], stage: dict[str, Any]) -> dict[str, Any]:
    best = stage.get("best", {})
    if not best or best.get("status") == "rejected_all":
        return runtime
    updated = dict(runtime)
    updated["model_version"] = f"{runtime.get('model_version', 'mainline')}-{stage['stage']}"
    updated["threshold_source"] = f"{stage['stage']}:{best.get('id')}"
    if best.get("mask_channel_postprocess"):
        updated["mask_channel_postprocess"] = best["mask_channel_postprocess"]
    if best.get("segmenter_threshold") is not None:
        updated["segmenter_threshold"] = float(best["segmenter_threshold"])
    if best.get("fusion"):
        updated["fusion"] = best["fusion"]
        if best.get("calibration", {}).get("method") == "identity":
            updated["calibration"] = best["calibration"]
    if best.get("soup_checkpoint"):
        updated["model_members"] = [
            {
                "id": Path(best["soup_checkpoint"]).stem,
                "fold": int((_members_from_runtime(runtime) or [{"fold": 0}])[0].get("fold", 0)),
                "timm_name": str((_members_from_runtime(runtime) or [{"timm_name": "convnext_small.fb_in1k"}])[0].get("timm_name")),
                "checkpoint_path": best["soup_checkpoint"],
                "channels": int(runtime.get("input_channels", 6)),
            }
        ]
        updated["member_weights"] = [1.0]
        updated["member_weight_source"] = "seed_soup"
    return updated


def _summary_rows(stages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    for stage in stages:
        baseline = stage.get("baseline", {})
        best_id = stage.get("best", {}).get("id")
        for candidate in stage.get("candidates", []):
            merged = bool(candidate.get("promotion_passed")) and candidate.get("id") == best_id
            rows.append(
                {
                    "stage": stage["stage"],
                    "candidate": candidate.get("id"),
                    "changed_factor": candidate.get("changed_factor"),
                    "lidc_auc_delta": _delta(candidate, baseline, "internal_lidc", "auc"),
                    "lidc_f1_delta": _delta(candidate, baseline, "internal_lidc", "f1"),
                    "lndb_auc_delta": _delta(candidate, baseline, "external_lndb", "auc"),
                    "lndb_f1_delta": _delta(candidate, baseline, "external_lndb", "f1"),
                    "lndb_sensitivity_delta": _delta(candidate, baseline, "external_lndb", "sensitivity"),
                    "lndb_specificity_delta": _delta(candidate, baseline, "external_lndb", "specificity"),
                    "decision": "merged" if merged else "dropped",
                    "reason": candidate.get("promotion_reason"),
                    "runtime_effect": "updates_runtime" if merged else "report_only",
                }
            )
    return rows


def _write_runtime_yaml(path: str | Path, runtime: dict[str, Any]) -> Path:
    import yaml

    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(yaml.safe_dump({"runtime": runtime}, sort_keys=False, allow_unicode=True), encoding="utf-8")
    return p


def _write_stage_report(config: dict[str, Any], stage: dict[str, Any]) -> None:
    out_dir = Path(config["experiment"]["output_dir"])
    write_json(out_dir / f"{stage['stage']}_summary.json", stage)
    rows = _summary_rows([stage])
    write_csv(out_dir / f"{stage['stage']}_summary.csv", rows, list(rows[0].keys()) if rows else ["stage", "candidate"])
    write_markdown(
        out_dir / f"{stage['stage']}_summary.md",
        f"{stage['stage']} Ablation",
        {
            "Boundary": config["experiment"].get("boundary", ""),
            "Decision Table": _markdown_table(rows),
        },
    )


def _markdown_table(rows: list[dict[str, Any]]) -> str:
    table = [
        "| Stage | Candidate | Factor | LIDC dAUC | LDNb dAUC | LDNb dF1 | LDNb dSens | Decision | Reason |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | --- | --- |",
    ]
    for row in rows:
        table.append(
            "| "
            + " | ".join(
                [
                    str(row.get("stage")),
                    str(row.get("candidate")),
                    str(row.get("changed_factor")),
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
    return "\n".join(table)


def _write_summary(config: dict[str, Any], stages: list[dict[str, Any]], runtime: dict[str, Any]) -> dict[str, Any]:
    rows = _summary_rows(stages)
    out = config["experiment"]
    promoted_runtime_path = Path(out["output_dir"]) / "promoted_runtime.yml"
    _write_runtime_yaml(promoted_runtime_path, runtime)
    summary = {
        "boundary": out.get("boundary", ""),
        "stages": stages,
        "summary_rows": rows,
        "promoted_runtime": runtime,
        "promoted_runtime_path": str(promoted_runtime_path).replace("\\", "/"),
        "runtime_config_path": out["runtime_config"],
    }
    write_json(out["summary_json"], summary)
    write_csv(out["summary_csv"], rows, list(rows[0].keys()) if rows else ["stage", "candidate"])
    write_markdown(
        out["summary_md"],
        "Four-Point Mainline Optimization Summary",
        {
            "Boundary": out.get("boundary", ""),
            "Merge And Drop Summary": _markdown_table(rows),
            "Promoted Runtime": f"```json\n{json.dumps(runtime, ensure_ascii=False, indent=2)}\n```",
        },
    )
    return summary


def promote_runtime(summary: dict[str, Any]) -> Path:
    import yaml

    path = Path(summary["runtime_config_path"])
    payload = load_yaml(path)
    payload["runtime"] = summary["promoted_runtime"]
    path.write_text(yaml.safe_dump(payload, sort_keys=False, allow_unicode=True), encoding="utf-8")
    return path


def run(config_path: str | Path, *, stage: str = "all", promote: bool = False) -> dict[str, Any]:
    config = load_yaml(config_path)
    runtime_payload = load_yaml(config["experiment"]["runtime_config"])
    runtime = dict(runtime_payload["runtime"])
    defaults = dict(config.get("runtime_defaults", {}))
    defaults["tta_views"] = runtime.get("tta_views") or defaults.get("tta_views") or [{"name": "identity", "crop_pct": 1.0}]
    stages: list[dict[str, Any]] = []
    stage_fns = {
        "quality_gate": _stage_quality_gate,
        "mask_threshold_lcc": _stage_mask_threshold_lcc,
        "logit_fusion": _stage_logit_fusion,
        "seed_soup": _stage_seed_soup,
    }
    selected = list(stage_fns) if stage == "all" else [stage]
    for stage_name in selected:
        stage_report = stage_fns[stage_name](config, runtime, defaults)
        stages.append(stage_report)
        _write_stage_report(config, stage_report)
        runtime = _apply_best_to_runtime(runtime, stage_report)
    summary = _write_summary(config, stages, runtime)
    if promote:
        promote_runtime(summary)
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Run the four staged optimizations for the 6-channel mainline.")
    parser.add_argument("--config", default="configs/experiments/mainline_four_point_optimization.yml")
    parser.add_argument("--stage", choices=["all", "quality_gate", "mask_threshold_lcc", "logit_fusion", "seed_soup"], default="all")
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
