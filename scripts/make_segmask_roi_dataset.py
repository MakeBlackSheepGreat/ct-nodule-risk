from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.models.roi_segmenter import RoiSegmenterPredictor, extract_2p5d_slice_stack  # noqa: E402
from src.reports.writers import write_json, write_markdown  # noqa: E402


def _read_csv(path: str | Path) -> list[dict[str, str]]:
    with Path(path).open("r", newline="", encoding="utf-8") as f:
        return [dict(row) for row in csv.DictReader(f)]


def _write_csv(path: str | Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _resize_2d_channels(image: np.ndarray, size: int, mode: str) -> np.ndarray:
    import torch
    import torch.nn.functional as F

    tensor = torch.from_numpy(image.astype(np.float32)).unsqueeze(0)
    kwargs = {"size": (size, size), "mode": mode}
    if mode in {"bilinear", "bicubic"}:
        kwargs["align_corners"] = False
    resized = F.interpolate(tensor, **kwargs)
    return resized[0].detach().cpu().numpy().astype(np.float32)


def _append_binary_mask(stack: np.ndarray, mask: np.ndarray, threshold: float) -> np.ndarray:
    binary = (mask >= threshold).astype(np.float32)
    if binary.ndim == 2:
        binary = binary[None, ...]
    return np.concatenate([stack.astype(np.float32), binary.astype(np.float32)], axis=0)


def _safe_id(row: dict[str, str]) -> str:
    return row.get("sample_id") or row.get("nodule_id") or Path(row["input_path"]).stem


def build_lidc_from_3d(
    *,
    source_csv: str | Path,
    baseline_dir: str | Path,
    segmask_dir: str | Path,
    baseline_csv: str | Path,
    segmask_csv: str | Path,
    image_size: int,
    channels: int,
) -> dict[str, Any]:
    rows = _read_csv(source_csv)
    Path(baseline_dir).mkdir(parents=True, exist_ok=True)
    Path(segmask_dir).mkdir(parents=True, exist_ok=True)
    baseline_rows: list[dict[str, Any]] = []
    segmask_rows: list[dict[str, Any]] = []
    skipped: list[dict[str, str]] = []
    for row in rows:
        if row.get("label") not in {"0", "1"}:
            continue
        source_path = Path(row.get("input_path", ""))
        if not source_path.exists():
            skipped.append({"sample_id": _safe_id(row), "reason": "source_npz_missing"})
            continue
        try:
            with np.load(source_path, allow_pickle=False) as data:
                image = np.asarray(data["image"], dtype=np.float32)
                mask = np.asarray(data["mask"], dtype=np.float32)
            stack, center_mask, center_z = extract_2p5d_slice_stack(image, mask, channels=channels)
            stack = _resize_2d_channels(stack, image_size, "bilinear")
            mask_2d = _resize_2d_channels(center_mask, image_size, "nearest")
        except Exception as exc:
            skipped.append({"sample_id": _safe_id(row), "reason": f"conversion_failed:{exc}"})
            continue
        sample_id = _safe_id(row)
        baseline_path = Path(baseline_dir) / f"{sample_id}.npz"
        segmask_path = Path(segmask_dir) / f"{sample_id}.npz"
        np.savez_compressed(
            baseline_path,
            image=stack.astype(np.float32),
            source_volume_path=str(source_path).replace("\\", "/"),
            source_center_z=np.asarray(center_z, dtype=np.int16),
        )
        np.savez_compressed(
            segmask_path,
            image=_append_binary_mask(stack, mask_2d, threshold=0.5).astype(np.float32),
            mask=mask_2d.astype(np.float32),
            source_volume_path=str(source_path).replace("\\", "/"),
            source_center_z=np.asarray(center_z, dtype=np.int16),
        )
        common = {
            "sample_id": sample_id,
            "case_id": row.get("case_id", ""),
            "patient_id": row.get("patient_id", ""),
            "nodule_id": row.get("nodule_id", sample_id),
            "preview_path": row.get("preview_path", ""),
            "label": row["label"],
            "source_dataset": row.get("source_dataset", "LIDC-IDRI"),
            "split": row.get("split", ""),
            "fold": row.get("fold", ""),
            "mask_source": "lidc_xml_edgeMap_contour",
            "mask_channel_kind": "binary_center_slice",
            "channels_without_mask": channels,
            "image_size": image_size,
        }
        baseline_rows.append(
            {
                **common,
                "input_path": str(baseline_path).replace("\\", "/"),
                "input_type": "roi_2p5d_from_3d_npz",
                "channels": channels,
            }
        )
        segmask_rows.append(
            {
                **common,
                "input_path": str(segmask_path).replace("\\", "/"),
                "input_type": "roi_2p5d_segmask_npz",
                "channels": channels + 1,
            }
        )
    fieldnames = [
        "sample_id",
        "case_id",
        "patient_id",
        "nodule_id",
        "input_path",
        "preview_path",
        "input_type",
        "label",
        "source_dataset",
        "split",
        "fold",
        "mask_source",
        "mask_channel_kind",
        "channels_without_mask",
        "channels",
        "image_size",
    ]
    _write_csv(baseline_csv, baseline_rows, fieldnames)
    _write_csv(segmask_csv, segmask_rows, fieldnames)
    return {
        "source_csv": str(source_csv),
        "baseline_csv": str(baseline_csv),
        "segmask_csv": str(segmask_csv),
        "baseline_rows": len(baseline_rows),
        "segmask_rows": len(segmask_rows),
        "skipped_count": len(skipped),
        "skipped_sample": skipped[:20],
        "fold_counts": {str(fold): sum(1 for row in segmask_rows if str(row.get("fold")) == str(fold)) for fold in range(5)},
        "label_counts": {label: sum(1 for row in segmask_rows if str(row.get("label")) == label) for label in ["0", "1"]},
    }


def build_lndb_with_predicted_mask(
    *,
    source_csv: str | Path,
    output_dir: str | Path,
    output_csv: str | Path,
    segmenter_checkpoint: str | Path,
    segmenter_channels: int,
    segmenter_base_channels: int,
    segmenter_image_size: int,
    segmenter_threshold: float,
    channels: int,
) -> dict[str, Any]:
    rows = _read_csv(source_csv)
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    predictor = RoiSegmenterPredictor(
        checkpoint_path=segmenter_checkpoint,
        in_channels=segmenter_channels,
        base_channels=segmenter_base_channels,
        image_size=segmenter_image_size,
        threshold=segmenter_threshold,
    )
    output_rows: list[dict[str, Any]] = []
    skipped: list[dict[str, str]] = []
    for row in rows:
        if row.get("status") != "processed" or row.get("label") not in {"0", "1"}:
            continue
        source_path = Path(row.get("input_path", ""))
        if not source_path.exists():
            skipped.append({"sample_id": _safe_id(row), "reason": "source_npz_missing"})
            continue
        try:
            with np.load(source_path, allow_pickle=False) as data:
                stack = np.asarray(data["image"], dtype=np.float32)
            if stack.ndim == 2:
                stack = stack[None, ...]
            if stack.shape[0] < channels:
                stack = np.concatenate([stack, np.repeat(stack[-1:], channels - stack.shape[0], axis=0)], axis=0)
            elif stack.shape[0] > channels:
                start = max(0, (stack.shape[0] - channels) // 2)
                stack = stack[start : start + channels]
            probability = predictor.predict_mask(source_path)
            if probability.shape != stack.shape[-2:]:
                probability = _resize_2d_channels(probability[None, ...], int(stack.shape[-1]), "bilinear")[0]
            image = _append_binary_mask(stack, probability[None, ...], threshold=segmenter_threshold)
        except Exception as exc:
            skipped.append({"sample_id": _safe_id(row), "reason": f"conversion_failed:{exc}"})
            continue
        sample_id = _safe_id(row)
        output_path = Path(output_dir) / f"{sample_id}.npz"
        np.savez_compressed(
            output_path,
            image=image.astype(np.float32),
            predicted_mask=(probability >= segmenter_threshold).astype(np.float32),
            predicted_mask_probability=probability.astype(np.float32),
            source_roi_path=str(source_path).replace("\\", "/"),
        )
        output_rows.append(
            {
                **row,
                "input_path": str(output_path).replace("\\", "/"),
                "input_type": "roi_2p5d_segmask_npz",
                "mask_source": "roi_2p5d_unet_segmenter_predicted",
                "mask_channel_kind": "binary_predicted_center_slice",
                "segmenter_checkpoint": str(segmenter_checkpoint).replace("\\", "/"),
                "channels": channels + 1,
                "status": "processed",
            }
        )
    fieldnames = list(rows[0].keys()) if rows else []
    for extra in ["mask_source", "mask_channel_kind", "segmenter_checkpoint", "channels"]:
        if extra not in fieldnames:
            fieldnames.append(extra)
    _write_csv(output_csv, output_rows, fieldnames)
    return {
        "source_csv": str(source_csv),
        "output_csv": str(output_csv),
        "output_rows": len(output_rows),
        "skipped_count": len(skipped),
        "skipped_sample": skipped[:20],
        "label_counts": {label: sum(1 for row in output_rows if str(row.get("label")) == label) for label in ["0", "1"]},
        "segmenter_checkpoint": str(segmenter_checkpoint),
        "segmenter_threshold": segmenter_threshold,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Build ROI classification datasets with an added segmentation-mask channel.")
    parser.add_argument("--lidc-source-csv", default="data/processed/metadata/lidc_roi_volume_1mm_dataset.csv")
    parser.add_argument("--lidc-baseline-dir", default="data/processed/roi_2p5d_from_3d_npz")
    parser.add_argument("--lidc-segmask-dir", default="data/processed/roi_2p5d_segmask_npz")
    parser.add_argument("--lidc-baseline-csv", default="data/processed/metadata/lidc_roi_2p5d_from_3d_dataset.csv")
    parser.add_argument("--lidc-segmask-csv", default="data/processed/metadata/lidc_roi_2p5d_segmask_dataset.csv")
    parser.add_argument("--lndb-source-csv", default="data/processed/metadata/lndb_labeled_roi_preprocessed.csv")
    parser.add_argument("--lndb-segmask-dir", default="data/processed/lndb_labeled_roi_segmask_npz")
    parser.add_argument("--lndb-segmask-csv", default="data/processed/metadata/lndb_labeled_roi_segmask_preprocessed.csv")
    parser.add_argument("--segmenter-checkpoint", default="artifacts/checkpoints/roi-2p5d-unet-segmenter_fold0_best.pt")
    parser.add_argument("--segmenter-input-channels", type=int, default=5)
    parser.add_argument("--segmenter-base-channels", type=int, default=24)
    parser.add_argument("--segmenter-image-size", type=int, default=128)
    parser.add_argument("--segmenter-threshold", type=float, default=0.5)
    parser.add_argument("--channels", type=int, default=5)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--output", default="artifacts/reports/segmask_classification/segmask_dataset_build_report.json")
    args = parser.parse_args()
    report = {
        "status": "completed",
        "purpose": "single-factor ROI segmentation mask channel ablation for ConvNeXt-Small classification",
        "lidc": build_lidc_from_3d(
            source_csv=args.lidc_source_csv,
            baseline_dir=args.lidc_baseline_dir,
            segmask_dir=args.lidc_segmask_dir,
            baseline_csv=args.lidc_baseline_csv,
            segmask_csv=args.lidc_segmask_csv,
            image_size=args.image_size,
            channels=args.channels,
        ),
        "lndb": build_lndb_with_predicted_mask(
            source_csv=args.lndb_source_csv,
            output_dir=args.lndb_segmask_dir,
            output_csv=args.lndb_segmask_csv,
            segmenter_checkpoint=args.segmenter_checkpoint,
            segmenter_channels=args.segmenter_input_channels,
            segmenter_base_channels=args.segmenter_base_channels,
            segmenter_image_size=args.segmenter_image_size,
            segmenter_threshold=args.segmenter_threshold,
            channels=args.channels,
        ),
        "boundary": (
            "LIDC mask channel uses contour-derived ROI masks; LDNb mask channel uses the frozen ROI segmenter. "
            "This does not make the system a full-CT nodule detector."
        ),
    }
    write_json(args.output, report)
    write_markdown(
        Path(args.output).with_suffix(".md"),
        "Segmentation-Mask ROI Dataset Build",
        {
            "LIDC": json.dumps(report["lidc"], ensure_ascii=False, indent=2),
            "LDNb": json.dumps(report["lndb"], ensure_ascii=False, indent=2),
            "Boundary": report["boundary"],
        },
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
