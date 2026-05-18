from __future__ import annotations

import argparse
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
from scripts.run_second_round_refinement import _second_round_gate  # noqa: E402
from src.metrics.calibration import apply_calibration, calibration_metrics, fit_platt  # noqa: E402
from src.models.fusion import fit_logit_stack, fuse_member_scores  # noqa: E402
from src.reports.writers import write_csv, write_json, write_markdown  # noqa: E402
from src.utils.config import load_yaml  # noqa: E402


def _fmt(value: Any) -> str:
    if value is None or value == "":
        return "n/a"
    if isinstance(value, float):
        return f"{value:.4f}"
    return str(value)


def _safe_name(value: str) -> str:
    return "".join(ch if ch.isalnum() or ch in {"-", "_", "."} else "_" for ch in value)


def _rows_fingerprint(rows: list[dict[str, Any]], members: list[dict[str, Any]]) -> str:
    h = hashlib.sha256()
    h.update(json.dumps(members, sort_keys=True, ensure_ascii=False).encode("utf-8"))
    for row in rows:
        h.update(str(row.get("sample_id") or row.get("nodule_id") or row.get("input_path")).encode("utf-8"))
        h.update(str(row.get("input_path", "")).encode("utf-8"))
    return h.hexdigest()[:16]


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


def _predict_member_cached(
    *,
    member: dict[str, Any],
    rows: list[dict[str, Any]],
    defaults: dict[str, Any],
    cache_dir: Path,
    dataset_id: str,
) -> list[float]:
    import torch

    cache_dir.mkdir(parents=True, exist_ok=True)
    fingerprint = _rows_fingerprint(rows, [member])
    cache_path = cache_dir / f"{_safe_name(dataset_id)}__{_safe_name(str(member.get('id') or Path(member['checkpoint_path']).stem))}__{fingerprint}.npy"
    if cache_path.exists():
        values = np.load(cache_path).astype(np.float64).tolist()
        if len(values) == len(rows):
            return [float(item) for item in values]

    device_policy = str(defaults.get("device_policy", "auto"))
    device = "cuda" if device_policy == "auto" and torch.cuda.is_available() else "cpu"
    if device_policy in {"cpu", "cuda"}:
        device = device_policy
    views = defaults.get("tta_views") or [{"name": "identity", "crop_pct": 1.0}]
    batch_size = int(defaults.get("batch_size", 16))
    model, channels, _ = _load_checkpoint_model(member, device)
    scores: list[float] = []
    for start in range(0, len(rows), batch_size):
        chunk = rows[start : start + batch_size]
        images = np.stack([_load_image(row["input_path"], channels) for row in chunk], axis=0)
        tensor = torch.from_numpy(images).to(device)
        view_scores: list[np.ndarray] = []
        with torch.no_grad():
            for view in views:
                logits = model(_apply_view(tensor, view))
                probabilities = torch.softmax(logits, dim=1)[:, 1]
                view_scores.append(probabilities.detach().cpu().numpy())
        scores.extend(np.mean(np.stack(view_scores, axis=0), axis=0).tolist())
    np.save(cache_path, np.asarray(scores, dtype=np.float32))
    return [float(item) for item in scores]


def _read_branch_rows(branch: dict[str, Any], folds: list[int]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    data = branch.get("dataset", {})
    internal_rows: list[dict[str, Any]] = []
    for fold in folds:
        internal_rows.extend(_lidc_rows(data["internal_csv"], fold))
    external_rows = _external_rows(data["external_csv"])
    return internal_rows, external_rows


def _row_key(row: dict[str, Any]) -> str:
    return str(row.get("sample_id") or row.get("nodule_id") or row.get("case_id") or row.get("input_path"))


def _align_rows(row_sets: list[list[dict[str, Any]]]) -> list[list[dict[str, Any]]]:
    if not row_sets:
        return []
    maps = [{_row_key(row): row for row in rows} for rows in row_sets]
    common = set(maps[0])
    for row_map in maps[1:]:
        common &= set(row_map)
    ordered = [key for key in maps[0] if key in common]
    return [[row_map[key] for key in ordered] for row_map in maps]


def _branch_scores(
    *,
    branch: dict[str, Any],
    rows: list[dict[str, Any]],
    defaults: dict[str, Any],
    cache_dir: Path,
    dataset_id: str,
    fold_specific: bool,
) -> list[float]:
    members = [member for member in branch.get("members", []) if Path(member.get("checkpoint_path", "")).exists()]
    if not members or not rows:
        return []
    branch_weights = branch.get("member_weights")
    if fold_specific:
        scores_by_index = np.zeros(len(rows), dtype=np.float64)
        by_fold = {str(member.get("fold")): member for member in members}
        for fold, member in by_fold.items():
            indexed = [(index, row) for index, row in enumerate(rows) if str(row.get("fold")) == fold]
            if not indexed:
                continue
            fold_scores = _predict_member_cached(
                member=member,
                rows=[row for _, row in indexed],
                defaults=defaults,
                cache_dir=cache_dir,
                dataset_id=f"{dataset_id}_fold{fold}",
            )
            for (index, _), score in zip(indexed, fold_scores, strict=False):
                scores_by_index[index] = float(score)
        if np.count_nonzero(scores_by_index) == 0:
            return []
        return scores_by_index.tolist()
    by_member = [
        _predict_member_cached(
            member=member,
            rows=rows,
            defaults=defaults,
            cache_dir=cache_dir,
            dataset_id=dataset_id,
        )
        for member in members
    ]
    matrix = np.asarray(by_member, dtype=np.float64)
    if branch_weights and len(branch_weights) == matrix.shape[0]:
        weights = np.asarray(branch_weights, dtype=np.float64)
    else:
        weights = np.ones(matrix.shape[0], dtype=np.float64)
    weights = weights / weights.sum()
    return np.average(matrix, axis=0, weights=weights).tolist()


def _aligned_branch_matrices(config: dict[str, Any]) -> tuple[list[dict[str, Any]], list[dict[str, Any]], np.ndarray, np.ndarray, list[str]]:
    folds = [int(item) for item in config.get("data", {}).get("folds", [0, 1, 2, 3, 4])]
    defaults = config.get("defaults", {})
    configured_cache = config.get("cache", {}).get("prediction_cache_dir")
    cache_dir = Path(configured_cache) if configured_cache else Path(config["experiment"]["output_dir"]) / "prediction_cache"
    branch_payloads: list[dict[str, Any]] = []
    branch_ids: list[str] = []
    for branch in config.get("branches", []):
        internal_rows, external_rows = _read_branch_rows(branch, folds)
        branch_payloads.append({"branch": branch, "internal_rows": internal_rows, "external_rows": external_rows})
        branch_ids.append(str(branch["id"]))
    aligned_internal = _align_rows([payload["internal_rows"] for payload in branch_payloads])
    aligned_external = _align_rows([payload["external_rows"] for payload in branch_payloads])
    if not aligned_internal or not aligned_external:
        return [], [], np.empty((0, 0)), np.empty((0, 0)), []
    internal_rows_ref = aligned_internal[0]
    external_rows_ref = aligned_external[0]
    internal_scores: list[list[float]] = []
    external_scores: list[list[float]] = []
    kept_branch_ids: list[str] = []
    for payload, internal_rows, external_rows in zip(branch_payloads, aligned_internal, aligned_external, strict=False):
        branch = payload["branch"]
        branch_id = str(branch["id"])
        fold_specific = len({str(member.get("fold")) for member in branch.get("members", [])}) >= 5
        internal = _branch_scores(
            branch=branch,
            rows=internal_rows,
            defaults=defaults,
            cache_dir=cache_dir,
            dataset_id=f"{branch_id}_internal",
            fold_specific=fold_specific,
        )
        external = _branch_scores(
            branch=branch,
            rows=external_rows,
            defaults=defaults,
            cache_dir=cache_dir,
            dataset_id=f"{branch_id}_external",
            fold_specific=False,
        )
        if len(internal) != len(internal_rows) or len(external) != len(external_rows):
            continue
        internal_scores.append(internal)
        external_scores.append(external)
        kept_branch_ids.append(branch_id)
    return (
        internal_rows_ref,
        external_rows_ref,
        np.asarray(internal_scores, dtype=np.float64).T,
        np.asarray(external_scores, dtype=np.float64).T,
        kept_branch_ids,
    )


def _baseline_index(branch_ids: list[str], config: dict[str, Any]) -> int:
    target = str(config.get("search", {}).get("baseline_branch_id", branch_ids[0] if branch_ids else ""))
    if target in branch_ids:
        return branch_ids.index(target)
    return 0


def _search_indices(branch_ids: list[str], config: dict[str, Any]) -> list[int]:
    branch_cfg = {str(branch.get("id")): branch for branch in config.get("branches", [])}
    return [
        index
        for index, branch_id in enumerate(branch_ids)
        if bool(branch_cfg.get(branch_id, {}).get("include_in_search", True))
    ]


def _crossfit_logit_stack_scores(
    *,
    rows: list[dict[str, Any]],
    y_true: list[int],
    scores: np.ndarray,
    l2_c: float,
    random_state: int,
) -> list[float]:
    fold_keys = [str(row.get("fold", "")) for row in rows]
    folds = sorted({fold for fold in fold_keys if fold != ""})
    if len(folds) < 2:
        fusion = fit_logit_stack(y_true, scores, l2_c=l2_c, random_state=random_state)
        return [fuse_member_scores(row, fusion) for row in scores]

    output = np.zeros(scores.shape[0], dtype=np.float64)
    for fold in folds:
        valid_idx = np.asarray([index for index, key in enumerate(fold_keys) if key == fold], dtype=np.int64)
        train_idx = np.asarray([index for index, key in enumerate(fold_keys) if key != fold], dtype=np.int64)
        if valid_idx.size == 0 or train_idx.size == 0:
            continue
        train_y = [int(y_true[index]) for index in train_idx.tolist()]
        if len(set(train_y)) < 2:
            fusion = {"method": "probability_average", "status": "blocked_single_class_meta_fold"}
        else:
            fusion = fit_logit_stack(
                train_y,
                scores[train_idx],
                l2_c=l2_c,
                random_state=random_state,
            )
        for index in valid_idx.tolist():
            output[index] = fuse_member_scores(scores[index], fusion)
    return output.tolist()


def _report_from_scores(
    *,
    name: str,
    internal_rows: list[dict[str, Any]],
    internal_scores: list[float],
    external_rows: list[dict[str, Any]],
    external_scores: list[float],
    threshold: float,
    calibration: dict[str, Any],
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
        "calibration": calibration,
        "internal_lidc": _metrics_block(internal_rows, calibrated_internal, threshold),
        "external_lndb": _metrics_block(external_rows, calibrated_external, threshold),
        "internal_calibration": calibration_metrics(y_internal, calibrated_internal),
        "external_calibration": calibration_metrics(y_external, calibrated_external),
    }
    if extra:
        payload.update(extra)
    return payload


def _metric(report: dict[str, Any], block: str, metric: str) -> float | None:
    value = report.get(block, {}).get("metrics", {}).get(metric)
    return None if value is None else float(value)


def _delta(candidate: dict[str, Any], baseline: dict[str, Any], block: str, metric: str) -> float | None:
    value = _metric(candidate, block, metric)
    base = _metric(baseline, block, metric)
    if value is None or base is None:
        return None
    return value - base


def _rows(stage: dict[str, Any]) -> list[dict[str, Any]]:
    baseline = stage.get("baseline", {})
    best_id = stage.get("best", {}).get("id")
    rows = []
    for candidate in stage.get("candidates", []):
        merged = bool(candidate.get("promotion_passed")) and candidate.get("id") == best_id
        rows.append(
            {
                "candidate": candidate.get("id"),
                "method": candidate.get("fusion", {}).get("method"),
                "branches": ",".join(candidate.get("branches", [])),
                "lidc_auc": _metric(candidate, "internal_lidc", "auc"),
                "lidc_auc_delta": _delta(candidate, baseline, "internal_lidc", "auc"),
                "lndb_auc": _metric(candidate, "external_lndb", "auc"),
                "lndb_auc_delta": _delta(candidate, baseline, "external_lndb", "auc"),
                "lndb_f1": _metric(candidate, "external_lndb", "f1"),
                "lndb_f1_delta": _delta(candidate, baseline, "external_lndb", "f1"),
                "lndb_sensitivity": _metric(candidate, "external_lndb", "sensitivity"),
                "lndb_sensitivity_delta": _delta(candidate, baseline, "external_lndb", "sensitivity"),
                "decision": "merged" if merged else "dropped",
                "reason": candidate.get("promotion_reason"),
            }
        )
    return rows


def _markdown_table(rows: list[dict[str, Any]]) -> str:
    lines = [
        "| Candidate | Method | Branches | LIDC dAUC | LDNb AUC | LDNb dAUC | LDNb dF1 | LDNb dSens | Decision | Reason |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | --- | --- |",
    ]
    for row in rows:
        lines.append(
            "| "
            + " | ".join(
                [
                    str(row.get("candidate")),
                    str(row.get("method")),
                    str(row.get("branches")),
                    _fmt(row.get("lidc_auc_delta")),
                    _fmt(row.get("lndb_auc")),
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


def _best(candidates: list[dict[str, Any]]) -> dict[str, Any] | None:
    passed = [candidate for candidate in candidates if candidate.get("promotion_passed")]
    if not passed:
        return None
    return max(
        passed,
        key=lambda item: (
            _metric(item, "internal_lidc", "auc") or -1.0,
            _metric(item, "internal_lidc", "average_precision") or -1.0,
            _metric(item, "external_lndb", "auc") or -1.0,
            _metric(item, "external_lndb", "f1") or -1.0,
        ),
    )


def run(config_path: str | Path) -> dict[str, Any]:
    config = load_yaml(config_path)
    internal_rows, external_rows, internal_matrix, external_matrix, branch_ids = _aligned_branch_matrices(config)
    if internal_matrix.shape[1] == 0:
        raise RuntimeError("No compatible branch predictions were produced.")
    baseline_pos = _baseline_index(branch_ids, config)
    baseline_scores = internal_matrix[:, baseline_pos].tolist()
    external_baseline_scores = external_matrix[:, baseline_pos].tolist()
    platt = fit_platt([int(row["label"]) for row in internal_rows], baseline_scores)
    threshold = float(config.get("defaults", {}).get("threshold", 0.5))
    baseline = _report_from_scores(
        name=branch_ids[baseline_pos],
        internal_rows=internal_rows,
        internal_scores=baseline_scores,
        external_rows=external_rows,
        external_scores=external_baseline_scores,
        threshold=threshold,
        calibration=platt,
        extra={"branches": [branch_ids[baseline_pos]], "fusion": {"method": "single_branch"}},
    )
    candidates: list[dict[str, Any]] = []
    grid = [float(item) for item in config.get("search", {}).get("weight_grid", [0.5])]
    search_indices = _search_indices(branch_ids, config)
    for index_a_pos, index_a in enumerate(search_indices):
        for index_b in search_indices[index_a_pos + 1 :]:
            pair = [branch_ids[index_a], branch_ids[index_b]]
            pair_internal = internal_matrix[:, [index_a, index_b]]
            pair_external = external_matrix[:, [index_a, index_b]]
            for weight in grid:
                weights = [weight, 1.0 - weight]
                for method in ["probability_average", "logit_average"]:
                    fusion = {"method": method, "member_weights": weights}
                    internal_scores = [fuse_member_scores(row, fusion, weights) for row in pair_internal]
                    external_scores = [fuse_member_scores(row, fusion, weights) for row in pair_external]
                    calibration = fit_platt([int(row["label"]) for row in internal_rows], internal_scores)
                    candidate = _report_from_scores(
                        name=f"{pair[0]}__{pair[1]}__{method}__w{weight:.2f}",
                        internal_rows=internal_rows,
                        internal_scores=internal_scores,
                        external_rows=external_rows,
                        external_scores=external_scores,
                        threshold=threshold,
                        calibration=calibration,
                        extra={"branches": pair, "fusion": fusion},
                    )
                    candidate["promotion_passed"], candidate["promotion_reason"] = _second_round_gate(
                        candidate,
                        baseline,
                        internal_auc_tolerance=float(config["gate"].get("internal_auc_tolerance", 0.10)),
                        sensitivity_drop_tolerance=float(config["gate"].get("external_sensitivity_drop_tolerance", 0.03)),
                    )
                    candidates.append(candidate)
    if len(search_indices) >= 2 and "logit_stack" in config.get("search", {}).get("methods", []):
        stack_internal = internal_matrix[:, search_indices]
        stack_external = external_matrix[:, search_indices]
        stack_branch_ids = [branch_ids[index] for index in search_indices]
        y_internal = [int(row["label"]) for row in internal_rows]
        l2_c = float(config.get("search", {}).get("stacking_l2_c", 1.0))
        random_state = int(config.get("search", {}).get("random_state", 42))
        fusion = fit_logit_stack(
            y_internal,
            stack_internal,
            l2_c=l2_c,
            random_state=random_state,
        )
        internal_scores = _crossfit_logit_stack_scores(
            rows=internal_rows,
            y_true=y_internal,
            scores=stack_internal,
            l2_c=l2_c,
            random_state=random_state,
        )
        external_scores = [fuse_member_scores(row, fusion) for row in stack_external]
        candidate = _report_from_scores(
            name="search_branches_logit_stack",
            internal_rows=internal_rows,
            internal_scores=internal_scores,
            external_rows=external_rows,
            external_scores=external_scores,
            threshold=threshold,
            calibration={"method": "identity", "status": "stacking_output_probability"},
            extra={"branches": stack_branch_ids, "fusion": fusion, "internal_score_source": "meta_fold_cross_fit"},
        )
        candidate["promotion_passed"], candidate["promotion_reason"] = _second_round_gate(
            candidate,
            baseline,
            internal_auc_tolerance=float(config["gate"].get("internal_auc_tolerance", 0.10)),
            sensitivity_drop_tolerance=float(config["gate"].get("external_sensitivity_drop_tolerance", 0.03)),
        )
        candidates.append(candidate)

    stage = {"stage": "branch_fusion_search", "baseline": baseline, "candidates": candidates, "best": _best(candidates) or {"status": "rejected_all"}}
    rows = _rows(stage)
    out = config["experiment"]
    summary = {"config_path": str(config_path).replace("\\", "/"), "boundary": out.get("boundary", ""), "stage": stage, "summary_rows": rows}
    write_json(out["summary_json"], summary)
    write_csv(out["summary_csv"], rows, list(rows[0].keys()) if rows else ["candidate"])
    write_markdown(
        out["summary_md"],
        "Branch Fusion Search",
        {
            "Boundary": out.get("boundary", ""),
            "Results": _markdown_table(rows),
        },
    )
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Search branch-level fusion candidates for CT nodule classification.")
    parser.add_argument("--config", default="configs/experiments/branch_fusion_search.yml")
    args = parser.parse_args()
    summary = run(args.config)
    print(json.dumps({"summary_json": args.config, "rows": summary["summary_rows"]}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
