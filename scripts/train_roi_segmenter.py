from __future__ import annotations

import argparse
import csv
import random
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.explain.overlay import render_mask_overlay, save_overlay_image
from src.models.roi_segmenter import create_roi_segmenter, extract_2p5d_slice_stack
from src.reports.writers import write_json, write_markdown
from src.utils.amp import make_gradscaler
from src.utils.config import load_yaml
from src.utils.paths import ensure_dir, safe_relative_path


class RoiSegmentationDataset:
    def __init__(
        self,
        rows: list[dict[str, Any]],
        *,
        channels: int = 5,
        augment: bool = False,
        seed: int = 42,
    ) -> None:
        self.rows = rows
        self.channels = channels
        self.augment = augment
        self.seed = seed

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int):
        import torch

        row = self.rows[index]
        with np.load(row["input_path"], allow_pickle=False) as data:
            image = np.asarray(data["image"], dtype=np.float32)
            mask = np.asarray(data["mask"], dtype=np.float32)
        stack, target, z_index = extract_2p5d_slice_stack(image, mask, channels=self.channels)
        if self.augment:
            stack, target = _augment(stack, target, self.seed + index)
        return (
            torch.from_numpy(stack.astype(np.float32)),
            torch.from_numpy(target.astype(np.float32)),
            {
                "sample_id": row.get("sample_id", ""),
                "patient_id": row.get("patient_id", ""),
                "input_path": row.get("input_path", ""),
                "z_index": z_index,
            },
        )


def _augment(stack: np.ndarray, target: np.ndarray, seed: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    if rng.random() < 0.5:
        stack = stack[..., ::-1].copy()
        target = target[..., ::-1].copy()
    if rng.random() < 0.5:
        stack = stack[..., ::-1, :].copy()
        target = target[..., ::-1, :].copy()
    if rng.random() < 0.35:
        scale = float(rng.uniform(0.94, 1.06))
        shift = float(rng.uniform(-0.03, 0.03))
        stack = np.clip(stack * scale + shift, 0.0, 1.0)
    return stack, target


def _load_rows(dataset_csv: str | Path, fold: int) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    with Path(dataset_csv).open("r", newline="", encoding="utf-8") as file:
        rows = [
            row
            for row in csv.DictReader(file)
            if row.get("mask_present") in {"True", "true", "1"} and Path(row.get("input_path", "")).exists()
        ]
    train_rows = [row for row in rows if str(row.get("fold")) != str(fold)]
    val_rows = [row for row in rows if str(row.get("fold")) == str(fold)]
    train_patients = {row.get("patient_id") for row in train_rows}
    val_patients = {row.get("patient_id") for row in val_rows}
    leakage = sorted(patient for patient in train_patients & val_patients if patient)
    if leakage:
        raise ValueError(f"patient leakage detected for fold {fold}: {leakage[:5]}")
    return train_rows, val_rows, {
        "fold": fold,
        "train_samples": len(train_rows),
        "val_samples": len(val_rows),
        "train_patients": len(train_patients),
        "val_patients": len(val_patients),
        "leakage_detected": False,
    }


def _make_loader(rows: list[dict[str, Any]], config: dict[str, Any], *, shuffle: bool, augment: bool):
    import torch

    dataset = RoiSegmentationDataset(
        rows,
        channels=int(config["model"].get("input_channels", 5)),
        augment=augment,
        seed=int(config["train"].get("seed", 42)),
    )
    return torch.utils.data.DataLoader(
        dataset,
        batch_size=int(config["train"].get("batch_size", 16)),
        shuffle=shuffle,
        num_workers=int(config["train"].get("num_workers", 0)),
        pin_memory=torch.cuda.is_available(),
    )


def _dice_loss(logits, target, eps: float = 1e-6):
    import torch

    probability = torch.sigmoid(logits)
    dims = tuple(range(1, probability.ndim))
    intersection = (probability * target).sum(dim=dims)
    denominator = probability.sum(dim=dims) + target.sum(dim=dims)
    dice = (2.0 * intersection + eps) / (denominator + eps)
    return 1.0 - dice.mean()


def _loss(logits, target):
    import torch.nn.functional as F

    return 0.45 * F.binary_cross_entropy_with_logits(logits, target) + 0.55 * _dice_loss(logits, target)


def _segmentation_metrics(logits, target, threshold: float = 0.5) -> dict[str, float]:
    import torch

    probability = torch.sigmoid(logits)
    pred = probability >= threshold
    truth = target >= 0.5
    dims = tuple(range(1, pred.ndim))
    tp = (pred & truth).sum(dim=dims).float()
    fp = (pred & ~truth).sum(dim=dims).float()
    fn = (~pred & truth).sum(dim=dims).float()
    dice = ((2 * tp + 1e-6) / (2 * tp + fp + fn + 1e-6)).detach().cpu().numpy()
    iou = ((tp + 1e-6) / (tp + fp + fn + 1e-6)).detach().cpu().numpy()
    precision = ((tp + 1e-6) / (tp + fp + 1e-6)).detach().cpu().numpy()
    recall = ((tp + 1e-6) / (tp + fn + 1e-6)).detach().cpu().numpy()
    return {
        "dice": float(np.mean(dice)),
        "iou": float(np.mean(iou)),
        "precision": float(np.mean(precision)),
        "recall": float(np.mean(recall)),
    }


def _evaluate(model, loader, device: str, *, threshold: float = 0.5) -> dict[str, Any]:
    import torch

    model.eval()
    losses: list[float] = []
    metric_rows: list[dict[str, float]] = []
    with torch.no_grad():
        for images, masks, _metadata in loader:
            images = images.to(device=device, dtype=torch.float32)
            masks = masks.to(device=device, dtype=torch.float32)
            logits = model(images)
            losses.append(float(_loss(logits, masks).detach().cpu()))
            metric_rows.append(_segmentation_metrics(logits, masks, threshold=threshold))
    keys = ["dice", "iou", "precision", "recall"]
    return {
        "loss": float(np.mean(losses)) if losses else None,
        "sample_count": len(loader.dataset),
        **{key: float(np.mean([row[key] for row in metric_rows])) for key in keys},
    }


def _save_preview_samples(model, rows: list[dict[str, Any]], config: dict[str, Any], device: str, output_dir: Path) -> list[str]:
    import torch
    import torch.nn.functional as F

    preview_dir = ensure_dir(output_dir / "previews")
    paths: list[str] = []
    channels = int(config["model"].get("input_channels", 5))
    image_size = int(config["model"].get("image_size", 128))
    for index, row in enumerate(rows[: min(6, len(rows))], start=1):
        with np.load(row["input_path"], allow_pickle=False) as data:
            image = np.asarray(data["image"], dtype=np.float32)
            mask = np.asarray(data["mask"], dtype=np.float32)
        stack, target, _ = extract_2p5d_slice_stack(image, mask, channels=channels)
        tensor = torch.from_numpy(stack).unsqueeze(0).to(device=device, dtype=torch.float32)
        if tensor.shape[-2:] != (image_size, image_size):
            tensor = F.interpolate(tensor, size=(image_size, image_size), mode="bilinear", align_corners=False)
        with torch.no_grad():
            pred = torch.sigmoid(model(tensor))
            if pred.shape[-2:] != target.shape[-2:]:
                pred = F.interpolate(pred, size=target.shape[-2:], mode="bilinear", align_corners=False)
        center_image = stack[stack.shape[0] // 2]
        pred_mask = pred[0, 0].detach().cpu().numpy()
        truth_path = preview_dir / f"val_{index:02d}_truth.png"
        pred_path = preview_dir / f"val_{index:02d}_pred.png"
        save_overlay_image(truth_path, render_mask_overlay(center_image, target[0], color=(20, 184, 166), alpha=0.44))
        save_overlay_image(pred_path, render_mask_overlay(center_image, pred_mask >= 0.5, color=(37, 99, 235), alpha=0.44))
        paths.extend([safe_relative_path(truth_path), safe_relative_path(pred_path)])
    return paths


def train_from_config(config_path: str | Path, *, epochs_override: int | None = None) -> dict[str, Any]:
    import torch

    config = load_yaml(config_path)
    seed = int(config["train"].get("seed", 42))
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    fold = int(config["data"].get("fold", 0))
    train_rows, val_rows, split_summary = _load_rows(config["data"]["dataset_csv"], fold)
    train_loader = _make_loader(train_rows, config, shuffle=True, augment=bool(config["train"].get("augment", True)))
    val_loader = _make_loader(val_rows, config, shuffle=False, augment=False)
    device = "cuda" if torch.cuda.is_available() and str(config["train"].get("device_policy", "auto")) != "cpu" else "cpu"
    model = create_roi_segmenter(
        in_channels=int(config["model"].get("input_channels", 5)),
        base_channels=int(config["model"].get("base_channels", 24)),
    ).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(config["train"].get("learning_rate", 1e-3)),
        weight_decay=float(config["train"].get("weight_decay", 1e-4)),
    )
    epochs = int(epochs_override or config["train"].get("epochs", 8))
    threshold = float(config["train"].get("threshold", 0.5))
    amp = bool(config["train"].get("amp", True)) and device == "cuda"
    scaler = make_gradscaler("cuda", enabled=amp)
    output_dir = ensure_dir(config["output"].get("report_dir", "artifacts/reports/roi_segmenter"))
    checkpoint_dir = ensure_dir(config["output"].get("checkpoint_dir", "artifacts/checkpoints"))
    best_checkpoint = checkpoint_dir / str(config["output"].get("best_checkpoint_name", "roi-2p5d-unet-segmenter_fold0_best.pt"))
    history: list[dict[str, Any]] = []
    best_dice = -1.0
    best_epoch = 0
    best_validation: dict[str, Any] = {}
    for epoch in range(1, epochs + 1):
        model.train()
        losses: list[float] = []
        for images, masks, _metadata in train_loader:
            images = images.to(device=device, dtype=torch.float32)
            masks = masks.to(device=device, dtype=torch.float32)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=amp):
                logits = model(images)
                loss = _loss(logits, masks)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            losses.append(float(loss.detach().cpu()))
        validation = _evaluate(model, val_loader, device, threshold=threshold)
        if float(validation["dice"]) > best_dice:
            best_dice = float(validation["dice"])
            best_epoch = epoch
            best_validation = validation
            torch.save(
                {
                    "state_dict": model.state_dict(),
                    "model_family": config["model"].get("family", "roi_2p5d_unet_segmenter"),
                    "paper_route": config["model"].get("paper_route", "U-Net"),
                    "fold": fold,
                    "input_channels": int(config["model"].get("input_channels", 5)),
                    "base_channels": int(config["model"].get("base_channels", 24)),
                    "image_size": int(config["model"].get("image_size", 128)),
                    "best_epoch": best_epoch,
                    "best_dice": best_dice,
                    "threshold": threshold,
                },
                best_checkpoint,
            )
        history.append(
            {
                "epoch": epoch,
                "train_loss": float(np.mean(losses)) if losses else None,
                "validation": validation,
            }
        )
        print(
            f"epoch={epoch}/{epochs} train_loss={history[-1]['train_loss']:.4f} "
            f"val_dice={validation['dice']:.4f} val_iou={validation['iou']:.4f}",
            flush=True,
        )
    preview_paths = _save_preview_samples(model, val_rows, config, device, output_dir)
    report = {
        "status": "completed",
        "model_family": config["model"].get("family", "roi_2p5d_unet_segmenter"),
        "paper_basis": config["model"].get("paper_basis", []),
        "input": "2.5D ROI center stack",
        "target": "LIDC contour-derived center-slice mask",
        "fold": fold,
        "created_at": datetime.now(UTC).isoformat(),
        "dataset_csv": safe_relative_path(config["data"]["dataset_csv"]),
        "split_summary": split_summary,
        "device": device,
        "epochs": epochs,
        "batch_size": int(config["train"].get("batch_size", 16)),
        "threshold": threshold,
        "history": history,
        "best_epoch": best_epoch,
        "best_validation": best_validation,
        "best_checkpoint_path": safe_relative_path(best_checkpoint),
        "preview_paths": preview_paths,
        "warnings": [
            "roi_segmentation_not_full_ct_detection",
            "lidc_contour_derived_mask_not_manual_full_ct_segmentation",
            "fold0_internal_validation_only",
        ],
    }
    report_path = output_dir / "roi_2p5d_unet_segmenter_fold0_report.json"
    write_json(report_path, report)
    write_markdown(
        report_path.with_suffix(".md"),
        "ROI 2.5D U-Net Segmenter Fold0 Report",
        {
            "Status": f"status=completed\ncheckpoint={safe_relative_path(best_checkpoint)}",
            "Paper Basis": "\n".join(f"- {item}" for item in report["paper_basis"]),
            "Dataset": (
                f"dataset={safe_relative_path(config['data']['dataset_csv'])}\n"
                f"train_samples={split_summary['train_samples']}\n"
                f"val_samples={split_summary['val_samples']}\n"
                f"leakage_detected={split_summary['leakage_detected']}"
            ),
            "Best Validation": "\n".join(f"- {key}: {value}" for key, value in best_validation.items()),
            "Warnings": "\n".join(f"- {item}" for item in report["warnings"]),
        },
    )
    return report


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/train/roi_2p5d_unet_segmenter.yml")
    parser.add_argument("--epochs", type=int, default=None)
    args = parser.parse_args()
    report = train_from_config(args.config, epochs_override=args.epochs)
    print(f"best_dice={report['best_validation'].get('dice')} checkpoint={report['best_checkpoint_path']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
