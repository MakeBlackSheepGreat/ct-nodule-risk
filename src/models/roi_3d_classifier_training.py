from __future__ import annotations

import csv
import importlib.util
import json
import random
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from src.metrics.classification import binary_metrics
from src.models.roi_classifier_training import _split_rows
from src.reports.writers import write_json, write_markdown
from src.utils.amp import make_gradscaler
from src.utils.config import load_yaml
from src.utils.paths import ensure_dir, safe_relative_path

MAINLINE_3D_MODEL_FAMILY = "roi_3d_monai_resnet18"


def dependency_status() -> dict[str, bool]:
    return {
        "torch": importlib.util.find_spec("torch") is not None,
        "monai": importlib.util.find_spec("monai") is not None,
        "pandas": importlib.util.find_spec("pandas") is not None,
    }


def build_3d_training_plan(config_path: str | Path, dry_run: bool = True) -> dict[str, Any]:
    config = load_yaml(config_path)
    model = config.get("model", {})
    data = config.get("data", {})
    training = config.get("training", {})
    dataset_csv = data.get("roi_volume_dataset_csv", "data/processed/metadata/lidc_roi_volume_dataset.csv")
    deps = dependency_status()
    return {
        "created_at": datetime.now(UTC).isoformat(),
        "dry_run": dry_run,
        "config_path": str(config_path),
        "model_family": model.get("family", MAINLINE_3D_MODEL_FAMILY),
        "model_version_prefix": model.get("version_prefix", "roi-3d-monai-resnet18"),
        "patch_shape": [
            int(model.get("input_channels", 1)),
            int(model.get("patch_depth", 64)),
            int(model.get("patch_height", 128)),
            int(model.get("patch_width", 128)),
        ],
        "fold": training.get("fold", 0),
        "epochs": training.get("epochs", 30),
        "batch_size": training.get("batch_size", 1),
        "gradient_accumulation_steps": training.get("gradient_accumulation_steps", 4),
        "amp": bool(training.get("amp", True)),
        "roi_volume_dataset_csv": dataset_csv,
        "roi_volume_dataset_exists": Path(dataset_csv).exists(),
        "dependencies": deps,
        "can_start_training": deps["torch"] and deps["monai"] and Path(dataset_csv).exists() and not dry_run,
        "blocking_reasons": blocking_reasons(deps, dataset_csv),
        "status": "preparation_only" if dry_run else "ready_check",
    }


def blocking_reasons(deps: dict[str, bool], dataset_csv: str | Path) -> list[str]:
    reasons: list[str] = []
    if not deps["torch"]:
        reasons.append("torch_missing")
    if not deps["monai"]:
        reasons.append("monai_missing")
    if not Path(dataset_csv).exists():
        reasons.append("roi_volume_dataset_metadata_missing")
    return reasons


def write_3d_training_plan(config_path: str | Path, output_json: str | Path, dry_run: bool = True) -> dict[str, Any]:
    plan = build_3d_training_plan(config_path, dry_run=dry_run)
    write_json(output_json, plan)
    write_markdown(
        Path(output_json).with_suffix(".md"),
        "3D ROI Classifier Training Plan",
        {
            "Mainline": (
                f"model_family={plan['model_family']}\n"
                f"dry_run={plan['dry_run']}\n"
                f"can_start_training={plan['can_start_training']}"
            ),
            "Blocking Reasons": "\n".join(f"- {item}" for item in plan["blocking_reasons"]) or "- none",
            "Plan JSON": f"```json\n{json.dumps(plan, ensure_ascii=False, indent=2)}\n```",
        },
    )
    return plan


def _load_volume_rows(dataset_csv: str | Path) -> list[dict[str, Any]]:
    with Path(dataset_csv).open("r", newline="", encoding="utf-8") as f:
        rows = [dict(row) for row in csv.DictReader(f)]
    clean = [row for row in rows if row.get("label") in {"0", "1"} and Path(row.get("input_path", "")).exists()]
    if len(clean) < 4:
        raise ValueError("Need at least 4 labeled 3D ROI volume samples for training.")
    if len({row["label"] for row in clean}) < 2:
        raise ValueError("Need both binary classes for 3D ROI training.")
    return clean


class RoiVolumeNpzDataset:
    def __init__(self, rows: list[dict[str, Any]]):
        self.rows = rows

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int):
        import torch

        row = self.rows[index]
        with np.load(row["input_path"], allow_pickle=False) as data:
            image = np.asarray(data["image"], dtype=np.float32)
        if image.ndim == 3:
            image = image[None, :, :, :]
        if image.ndim != 4:
            raise ValueError(f"3D ROI volume must be C,D,H,W, got {image.shape}")
        return torch.from_numpy(image), torch.tensor(int(row["label"]), dtype=torch.long)


def _make_dataloader(rows: list[dict[str, Any]], batch_size: int, shuffle: bool):
    import torch

    return torch.utils.data.DataLoader(
        RoiVolumeNpzDataset(rows),
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=0,
        pin_memory=torch.cuda.is_available(),
    )


def _create_monai_resnet18(input_channels: int):
    from monai.networks.nets import resnet18

    return resnet18(spatial_dims=3, n_input_channels=input_channels, num_classes=2)


def _evaluate(model, loader, device: str) -> dict[str, Any]:
    import torch

    model.eval()
    y_true: list[int] = []
    y_score: list[float] = []
    total_loss = 0.0
    loss_fn = torch.nn.CrossEntropyLoss()
    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device)
            logits = model(images)
            loss = loss_fn(logits, labels)
            probabilities = torch.softmax(logits, dim=1)[:, 1]
            y_true.extend(int(item) for item in labels.cpu().tolist())
            y_score.extend(float(item) for item in probabilities.cpu().tolist())
            total_loss += float(loss.item()) * labels.numel()
    return {
        "loss": total_loss / max(1, len(y_true)),
        "metrics": binary_metrics(y_true, y_score, threshold=0.5),
        "sample_count": len(y_true),
    }


def train_3d_roi_classifier(
    config_path: str | Path,
    output_json: str | Path,
    overrides: dict[str, Any] | None = None,
) -> dict[str, Any]:
    import torch

    config = load_yaml(config_path)
    if overrides:
        training_overrides = overrides.get("training", {})
        if training_overrides:
            config.setdefault("training", {}).update(training_overrides)
    model_cfg = config.get("model", {})
    data_cfg = config.get("data", {})
    train_cfg = config.get("training", {})
    seed = int(train_cfg.get("seed", 42))
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    dataset_csv = data_cfg.get("roi_volume_dataset_csv", "data/processed/metadata/lidc_roi_volume_dataset.csv")
    rows = _load_volume_rows(dataset_csv)
    fold = train_cfg.get("fold", 0)
    train_rows, val_rows, split_summary = _split_rows(
        rows,
        val_fraction=float(train_cfg.get("val_fraction", 0.3)),
        fold=fold,
        seed=seed,
    )
    batch_size = int(train_cfg.get("batch_size", 1))
    epochs = int(train_cfg.get("epochs", 8))
    gradient_accumulation_steps = int(train_cfg.get("gradient_accumulation_steps", 4))
    learning_rate = float(train_cfg.get("learning_rate", 1e-4))
    input_channels = int(model_cfg.get("input_channels", 1))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = _create_monai_resnet18(input_channels=input_channels).to(device)

    class_counts = np.bincount([int(row["label"]) for row in train_rows], minlength=2)
    class_weights = class_counts.sum() / np.maximum(class_counts, 1)
    class_weights = class_weights / class_weights.mean()
    loss_fn = torch.nn.CrossEntropyLoss(weight=torch.tensor(class_weights, dtype=torch.float32, device=device))
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
    amp_enabled = bool(train_cfg.get("amp", True)) and device == "cuda"
    scaler = make_gradscaler("cuda", enabled=amp_enabled)
    train_loader = _make_dataloader(train_rows, batch_size, shuffle=True)
    val_loader = _make_dataloader(val_rows, batch_size, shuffle=False)

    history: list[dict[str, Any]] = []
    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        seen = 0
        optimizer.zero_grad(set_to_none=True)
        for step, (images, labels) in enumerate(train_loader, start=1):
            images = images.to(device)
            labels = labels.to(device)
            with torch.amp.autocast("cuda", enabled=amp_enabled):
                logits = model(images)
                loss = loss_fn(logits, labels) / max(1, gradient_accumulation_steps)
            scaler.scale(loss).backward()
            if step % gradient_accumulation_steps == 0 or step == len(train_loader):
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
            running_loss += float(loss.item()) * labels.numel() * max(1, gradient_accumulation_steps)
            seen += labels.numel()
        val_report = _evaluate(model, val_loader, device)
        history.append(
            {
                "epoch": epoch,
                "train_loss": running_loss / max(1, seen),
                "val_loss": val_report["loss"],
                "val_metrics": val_report["metrics"],
            }
        )

    val_report = _evaluate(model, val_loader, device)
    run_id = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    checkpoint_path = Path("artifacts/checkpoints") / f"{model_cfg.get('version_prefix', 'roi-3d-monai-resnet18')}_{run_id}_fold{split_summary.get('fold', fold)}.pt"
    ensure_dir(checkpoint_path.parent)
    torch.save(
        {
            "state_dict": model.state_dict(),
            "config": config,
            "model_family": model_cfg.get("family", MAINLINE_3D_MODEL_FAMILY),
            "classes": ["low", "high"],
            "fold": split_summary.get("fold", fold),
        },
        checkpoint_path,
    )
    report = {
        "run_id": run_id,
        "created_at": datetime.now(UTC).isoformat(),
        "status": "completed",
        "config_path": safe_relative_path(config_path),
        "model_family": model_cfg.get("family", MAINLINE_3D_MODEL_FAMILY),
        "model_version_prefix": model_cfg.get("version_prefix", "roi-3d-monai-resnet18"),
        "device": device,
        "cuda_available": bool(torch.cuda.is_available()),
        "dataset_csv": safe_relative_path(dataset_csv),
        "split_summary": split_summary,
        "epochs": epochs,
        "fold": split_summary.get("fold", fold),
        "batch_size": batch_size,
        "gradient_accumulation_steps": gradient_accumulation_steps,
        "learning_rate": learning_rate,
        "history": history,
        "validation": val_report,
        "checkpoint_path": safe_relative_path(checkpoint_path),
        "warnings": ["3d_training_not_promoted_until_threshold_sweep_and_error_analysis"],
    }
    write_json(output_json, report)
    write_markdown(
        Path(output_json).with_suffix(".md"),
        "3D ROI Classifier Training Report",
        {
            "Run": f"run_id={run_id}\ndevice={device}\ncheckpoint={safe_relative_path(checkpoint_path)}",
            "Split": json.dumps(split_summary, ensure_ascii=False, indent=2),
            "Validation Metrics": json.dumps(val_report["metrics"], ensure_ascii=False, indent=2),
            "Warnings": "\n".join(f"- {item}" for item in report["warnings"]),
        },
    )
    return report
