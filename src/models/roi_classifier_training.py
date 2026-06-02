from __future__ import annotations

import csv
import importlib.util
import itertools
import json
import math
import random
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from src.metrics.classification import binary_metrics
from src.preprocess.augmentation import AugmentationConfig, apply_augmentation, augmentation_config
from src.reports.writers import write_json, write_markdown
from src.utils.amp import make_gradscaler
from src.utils.config import load_yaml
from src.utils.paths import ensure_dir, safe_relative_path

MAINLINE_MODEL_FAMILY = "roi_2p5d_convnext_tiny"
MAINLINE_MODEL_VERSION = "roi-2p5d-convnext-tiny-mainline-v1"

PAPER_BACKED_CANDIDATES = [
    {
        "family": "roi_2p5d_convnext_tiny",
        "role": "mainline",
        "reason": "Modern convolutional backbone with practical 8GB GPU footprint for ROI classification.",
    },
    {
        "family": "roi_2p5d_resnet18",
        "role": "baseline",
        "reason": "ResNet-style CNN baseline for split, preprocessing, and leakage sanity checks.",
    },
    {
        "family": "lungdxformer_style_hybrid",
        "role": "upgrade_candidate",
        "reason": "Recent CNN/Transformer attention designs report strong LIDC performance but need heavier implementation and local validation.",
    },
    {
        "family": "radiomics_logreg",
        "role": "baseline",
        "reason": "Interpretable label/split sanity baseline before claiming deep model gains.",
    },
]


def dependency_status() -> dict[str, bool]:
    return {
        "torch": importlib.util.find_spec("torch") is not None,
        "timm": importlib.util.find_spec("timm") is not None,
        "pandas": importlib.util.find_spec("pandas") is not None,
    }


def build_training_plan(config_path: str | Path, dry_run: bool = True) -> dict[str, Any]:
    config = load_yaml(config_path)
    model = config.get("model", {})
    data = config.get("data", {})
    training = config.get("training", {})
    family = model.get("family", MAINLINE_MODEL_FAMILY)
    if family != MAINLINE_MODEL_FAMILY:
        role = "candidate_or_baseline"
    else:
        role = "mainline_classification_model"
    deps = dependency_status()
    can_train = deps["torch"] and deps["timm"] and Path(data.get("split_csv", "")).exists()
    return {
        "created_at": datetime.now(UTC).isoformat(),
        "dry_run": dry_run,
        "config_path": str(config_path),
        "model_family": family,
        "model_version_prefix": model.get("version_prefix", "roi-convnext-tiny"),
        "selected_role": role,
        "image_size": model.get("image_size", 224),
        "channels": model.get("channels", 5),
        "fold": training.get("fold", 1),
        "epochs": training.get("epochs", 8),
        "batch_size": training.get("batch_size", 4),
        "amp": bool(training.get("amp", True)),
        "roi_dir": data.get("roi_dir"),
        "roi_dataset_csv": data.get("roi_dataset_csv", "data/processed/metadata/lidc_roi_dataset.csv"),
        "split_csv": data.get("split_csv"),
        "split_exists": Path(data.get("split_csv", "")).exists(),
        "roi_dir_exists": Path(data.get("roi_dir", "")).exists(),
        "roi_dataset_exists": Path(data.get("roi_dataset_csv", "data/processed/metadata/lidc_roi_dataset.csv")).exists(),
        "dependencies": deps,
        "can_start_training": can_train and not dry_run,
        "blocking_reasons": blocking_reasons(deps, data),
        "candidate_route": PAPER_BACKED_CANDIDATES,
    }


def blocking_reasons(deps: dict[str, bool], data: dict[str, Any]) -> list[str]:
    reasons: list[str] = []
    if not deps["torch"]:
        reasons.append("torch_missing")
    if not deps["timm"]:
        reasons.append("timm_missing")
    if not Path(data.get("split_csv", "")).exists():
        reasons.append("split_csv_missing")
    if not Path(data.get("roi_dir", "")).exists():
        reasons.append("roi_dataset_missing")
    if not Path(data.get("roi_dataset_csv", "data/processed/metadata/lidc_roi_dataset.csv")).exists():
        reasons.append("roi_dataset_metadata_missing")
    return reasons


def write_training_plan(config_path: str | Path, output_json: str | Path, dry_run: bool = True) -> dict[str, Any]:
    plan = build_training_plan(config_path, dry_run=dry_run)
    write_json(output_json, plan)
    markdown_path = Path(output_json).with_suffix(".md")
    write_markdown(
        markdown_path,
        "ROI Classifier Training Plan",
        {
            "Mainline": (
                f"model_family={plan['model_family']}\n"
                f"selected_role={plan['selected_role']}\n"
                f"dry_run={plan['dry_run']}\n"
                f"can_start_training={plan['can_start_training']}"
            ),
            "Blocking Reasons": "\n".join(f"- {item}" for item in plan["blocking_reasons"]) or "- none",
            "Plan JSON": f"```json\n{json.dumps(plan, ensure_ascii=False, indent=2)}\n```",
        },
    )
    return plan


def _load_roi_rows(dataset_csv: str | Path) -> list[dict[str, Any]]:
    with Path(dataset_csv).open("r", newline="", encoding="utf-8") as f:
        rows = [dict(row) for row in csv.DictReader(f)]
    clean = [row for row in rows if row.get("label") in {"0", "1"} and Path(row.get("input_path", "")).exists()]
    if len(clean) < 4:
        raise ValueError("Need at least 4 labeled ROI samples for smoke training.")
    if len({row["label"] for row in clean}) < 2:
        raise ValueError("Need both binary classes for smoke training.")
    return clean


def _fold_split(
    rows: list[dict[str, Any]],
    fold: int | str,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]] | None:
    fold_text = str(fold)
    available_folds = sorted({row.get("fold", "") for row in rows if row.get("fold", "") != ""})
    if len(available_folds) < 2 or fold_text not in available_folds:
        return None
    val_rows = [row for row in rows if row.get("fold") == fold_text]
    train_rows = [row for row in rows if row.get("fold") != fold_text]
    if len({row["label"] for row in val_rows}) < 2 or len({row["label"] for row in train_rows}) < 2:
        return None
    train_patients = {row["patient_id"] for row in train_rows}
    val_patients = {row["patient_id"] for row in val_rows}
    leakage_patients = sorted(train_patients & val_patients)
    if leakage_patients:
        raise ValueError(f"Patient leakage detected for fold {fold_text}: {leakage_patients[:5]}")
    return train_rows, val_rows, {
        "strategy": "patient_level_kfold_from_metadata",
        "fold": fold_text,
        "available_folds": available_folds,
        "train_patients": len(train_patients),
        "val_patients": len(val_patients),
        "train_rows": len(train_rows),
        "val_rows": len(val_rows),
        "leakage_detected": False,
    }


def _patient_level_split(
    rows: list[dict[str, Any]],
    val_fraction: float = 0.3,
    seed: int = 42,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    patients = sorted({row["patient_id"] for row in rows})
    rng = random.Random(seed)
    rng.shuffle(patients)
    target = max(1, round(len(rows) * val_fraction))
    best: tuple[float, list[str]] | None = None
    for size in range(1, max(2, len(patients))):
        for combo in itertools.combinations(patients, size):
            val = [row for row in rows if row["patient_id"] in combo]
            train = [row for row in rows if row["patient_id"] not in combo]
            if len({row["label"] for row in val}) < 2 or len({row["label"] for row in train}) < 2:
                continue
            score = abs(len(val) - target)
            if best is None or score < best[0]:
                best = (score, list(combo))
    val_patients = set(best[1] if best else patients[:1])
    val_rows = [row for row in rows if row["patient_id"] in val_patients]
    train_rows = [row for row in rows if row["patient_id"] not in val_patients]
    return train_rows, val_rows, {
        "strategy": "patient_level_smoke_split",
        "seed": seed,
        "train_patients": len({row["patient_id"] for row in train_rows}),
        "val_patients": len({row["patient_id"] for row in val_rows}),
        "train_rows": len(train_rows),
        "val_rows": len(val_rows),
    }


def _split_rows(
    rows: list[dict[str, Any]],
    fold: int | str,
    val_fraction: float,
    seed: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    fold_result = _fold_split(rows, fold)
    if fold_result is not None:
        return fold_result
    return _patient_level_split(rows, val_fraction=val_fraction, seed=seed)


class RoiNpzDataset:
    def __init__(self, rows: list[dict[str, Any]], channels: int, augmentation: AugmentationConfig | None = None):
        self.rows = rows
        self.channels = channels
        self.augmentation = augmentation or AugmentationConfig()

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int):
        import torch

        row = self.rows[index]
        with np.load(row["input_path"], allow_pickle=False) as data:
            image = np.asarray(data["image"], dtype=np.float32)
        if image.ndim == 2:
            image = image[None, :, :]
        if image.shape[0] < self.channels:
            repeat_count = self.channels - image.shape[0]
            image = np.concatenate([image, np.repeat(image[-1:], repeat_count, axis=0)], axis=0)
        elif image.shape[0] > self.channels:
            start = max(0, (image.shape[0] - self.channels) // 2)
            image = image[start : start + self.channels]
        tensor = torch.from_numpy(image)
        tensor = apply_augmentation(tensor, self.augmentation)
        return tensor, torch.tensor(int(row["label"]), dtype=torch.long)


def _make_dataloader(
    rows: list[dict[str, Any]],
    channels: int,
    batch_size: int,
    shuffle: bool,
    augmentation: AugmentationConfig | None = None,
    sampler: Any | None = None,
):
    import torch

    return torch.utils.data.DataLoader(
        RoiNpzDataset(rows, channels, augmentation=augmentation),
        batch_size=batch_size,
        shuffle=shuffle if sampler is None else False,
        sampler=sampler,
        num_workers=0,
        pin_memory=torch.cuda.is_available(),
    )


def _soft_targets(labels, num_classes: int, label_smoothing: float = 0.0):
    import torch

    targets = torch.nn.functional.one_hot(labels, num_classes=num_classes).to(dtype=torch.float32)
    if label_smoothing <= 0:
        return targets
    return targets * (1.0 - label_smoothing) + label_smoothing / float(num_classes)


def _soft_classification_loss(logits, targets, class_weights=None, *, loss_name: str = "cross_entropy", focal_gamma: float = 2.0):
    import torch

    log_probs = torch.nn.functional.log_softmax(logits, dim=1)
    probs = torch.exp(log_probs)
    weighted_targets = targets
    if class_weights is not None:
        weighted_targets = targets * class_weights.unsqueeze(0)
    per_sample = -(weighted_targets * log_probs).sum(dim=1)
    if loss_name == "focal":
        pt = (targets * probs).sum(dim=1).clamp(min=1e-6, max=1.0)
        per_sample = ((1.0 - pt) ** focal_gamma) * per_sample
    elif loss_name not in {"cross_entropy", "ce"}:
        raise ValueError(f"Unsupported classification loss: {loss_name}")
    return per_sample.mean()


def _mixed_batch(images, labels, *, mixup_alpha: float, cutmix_alpha: float, label_smoothing: float):
    import torch

    num_classes = 2
    targets = _soft_targets(labels, num_classes=num_classes, label_smoothing=label_smoothing)
    if mixup_alpha <= 0 and cutmix_alpha <= 0:
        return images, targets, "none"
    use_cutmix = cutmix_alpha > 0 and (mixup_alpha <= 0 or float(torch.rand(())) < 0.5)
    alpha = cutmix_alpha if use_cutmix else mixup_alpha
    beta = torch.distributions.Beta(float(alpha), float(alpha))
    lam = float(beta.sample().to(images.device).item())
    index = torch.randperm(images.size(0), device=images.device)
    mixed_targets = lam * targets + (1.0 - lam) * targets[index]
    if not use_cutmix:
        return lam * images + (1.0 - lam) * images[index], mixed_targets, "mixup"

    _, _, height, width = images.shape
    cut_ratio = float((1.0 - lam) ** 0.5)
    cut_h = max(1, int(height * cut_ratio))
    cut_w = max(1, int(width * cut_ratio))
    center_y = int(torch.randint(0, height, ()).item())
    center_x = int(torch.randint(0, width, ()).item())
    y1 = max(0, center_y - cut_h // 2)
    y2 = min(height, center_y + cut_h // 2)
    x1 = max(0, center_x - cut_w // 2)
    x2 = min(width, center_x + cut_w // 2)
    mixed = images.clone()
    mixed[:, :, y1:y2, x1:x2] = images[index, :, y1:y2, x1:x2]
    adjusted_lam = 1.0 - ((y2 - y1) * (x2 - x1) / float(height * width))
    mixed_targets = adjusted_lam * targets + (1.0 - adjusted_lam) * targets[index]
    return mixed, mixed_targets, "cutmix"


def _balanced_sampler(rows: list[dict[str, Any]]):
    import torch

    labels = [int(row["label"]) for row in rows]
    class_counts = np.bincount(labels, minlength=2)
    sample_weights = [1.0 / max(1, class_counts[label]) for label in labels]
    return torch.utils.data.WeightedRandomSampler(sample_weights, num_samples=len(sample_weights), replacement=True)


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


def _timm_model_name(model_cfg: dict[str, Any]) -> str:
    family = model_cfg.get("family", MAINLINE_MODEL_FAMILY)
    return str(
        model_cfg.get(
            "timm_name",
            {
                "roi_2p5d_convnext_tiny": "convnext_tiny",
                "roi_2p5d_resnet18": "resnet18",
            }.get(family, family),
        )
    )


def train_roi_classifier(
    config_path: str | Path,
    output_json: str | Path,
    overrides: dict[str, Any] | None = None,
) -> dict[str, Any]:
    import timm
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

    dataset_csv = data_cfg.get("roi_dataset_csv", "data/processed/metadata/lidc_roi_dataset.csv")
    rows = _load_roi_rows(dataset_csv)
    fold = train_cfg.get("fold", 1)
    train_rows, val_rows, split_summary = _split_rows(
        rows,
        val_fraction=float(train_cfg.get("val_fraction", 0.3)),
        fold=fold,
        seed=seed,
    )
    channels = int(model_cfg.get("channels", 5))
    batch_size = int(train_cfg.get("batch_size", 4))
    epochs = int(train_cfg.get("epochs", 8))
    learning_rate = float(train_cfg.get("learning_rate", 5e-5))
    weight_decay = float(train_cfg.get("weight_decay", 1e-4))
    label_smoothing = float(train_cfg.get("label_smoothing", 0.0))
    loss_name = str(train_cfg.get("loss", "cross_entropy"))
    focal_gamma = float(train_cfg.get("focal_gamma", 2.0))
    class_weighting = str(train_cfg.get("class_weighting", "balanced"))
    balanced_sampler_enabled = bool(train_cfg.get("balanced_sampler", False))
    mixup_alpha = float(train_cfg.get("mixup_alpha", 0.0))
    cutmix_alpha = float(train_cfg.get("cutmix_alpha", 0.0))
    ema_decay = float(train_cfg.get("ema_decay", 0.0) or 0.0)
    swa_start_epoch = int(train_cfg.get("swa_start_epoch", 0) or 0)
    swa_lr = float(train_cfg.get("swa_lr", learning_rate))
    early_stopping_patience = int(train_cfg.get("early_stopping_patience", 0))
    scheduler_name = str(train_cfg.get("scheduler", "none"))
    warmup_epochs = int(train_cfg.get("warmup_epochs", 0))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    formal_training = split_summary["strategy"] == "patient_level_kfold_from_metadata" and len(rows) >= 100
    warnings: list[str] = []
    if not formal_training:
        warnings.extend(
            [
                "smoke_training_only_not_formal_performance",
                "small_roi_dataset_checkpoint_not_promoted",
            ]
        )
    pretrained_requested = bool(model_cfg.get("pretrained", False))
    timm_model_name = _timm_model_name(model_cfg)
    try:
        model = timm.create_model(
            timm_model_name,
            pretrained=pretrained_requested,
            in_chans=channels,
            num_classes=2,
        )
    except Exception as exc:
        warnings.append(f"pretrained_load_failed_fallback_random_init: {exc}")
        model = timm.create_model(timm_model_name, pretrained=False, in_chans=channels, num_classes=2)
    model.to(device)

    class_counts = np.bincount([int(row["label"]) for row in train_rows], minlength=2)
    class_weights = class_counts.sum() / np.maximum(class_counts, 1)
    class_weights = class_weights / class_weights.mean()
    class_weight_tensor = None
    if class_weighting != "none":
        class_weight_tensor = torch.tensor(class_weights, dtype=torch.float32, device=device)
    head_lr = train_cfg.get("head_learning_rate")
    backbone_lr = train_cfg.get("backbone_learning_rate")
    if head_lr is not None and backbone_lr is not None:
        head_names = ("head", "fc", "classifier")
        head_params = [p for name, p in model.named_parameters() if any(token in name for token in head_names)]
        head_param_ids = {id(param) for param in head_params}
        backbone_params = [p for p in model.parameters() if id(p) not in head_param_ids]
        if head_params and backbone_params:
            optimizer = torch.optim.AdamW(
                [
                    {"params": backbone_params, "lr": float(backbone_lr)},
                    {"params": head_params, "lr": float(head_lr)},
                ],
                weight_decay=weight_decay,
            )
        else:
            optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    else:
        optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    scheduler = None
    if scheduler_name == "warmup_cosine":
        def lr_lambda(epoch: int) -> float:
            if warmup_epochs > 0 and epoch < warmup_epochs:
                return float(epoch + 1) / float(warmup_epochs)
            progress = (epoch - warmup_epochs) / max(1, epochs - warmup_epochs)
            return 0.5 * (1.0 + math.cos(math.pi * min(1.0, max(0.0, progress))))

        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)
    amp_enabled = bool(train_cfg.get("amp", True)) and device == "cuda"
    scaler = make_gradscaler("cuda", enabled=amp_enabled)
    train_augmentation = augmentation_config(train_cfg.get("augmentation", {}))
    sampler = _balanced_sampler(train_rows) if balanced_sampler_enabled else None
    train_loader = _make_dataloader(train_rows, channels, batch_size, shuffle=True, augmentation=train_augmentation, sampler=sampler)
    val_loader = _make_dataloader(val_rows, channels, batch_size, shuffle=False)
    ema_state = None
    if ema_decay > 0:
        ema_state = {key: value.detach().clone() for key, value in model.state_dict().items()}
    swa_model = None
    swa_scheduler = None
    if swa_start_epoch > 0:
        swa_model = torch.optim.swa_utils.AveragedModel(model)
        swa_scheduler = torch.optim.swa_utils.SWALR(optimizer, swa_lr=swa_lr)

    history: list[dict[str, Any]] = []
    best_state_dict = None
    best_epoch = 0
    best_auc = -1.0
    epochs_without_improvement = 0
    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        seen = 0
        for images, labels in train_loader:
            images = images.to(device)
            labels = labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=amp_enabled):
                images_for_loss, targets, _ = _mixed_batch(
                    images,
                    labels,
                    mixup_alpha=mixup_alpha,
                    cutmix_alpha=cutmix_alpha,
                    label_smoothing=label_smoothing,
                )
                logits = model(images_for_loss)
                loss = _soft_classification_loss(
                    logits,
                    targets.to(device),
                    class_weight_tensor,
                    loss_name=loss_name,
                    focal_gamma=focal_gamma,
                )
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            if ema_state is not None:
                model_state = model.state_dict()
                for key, value in model_state.items():
                    if ema_state[key].is_floating_point():
                        ema_state[key].mul_(ema_decay).add_(value.detach(), alpha=1.0 - ema_decay)
                    else:
                        ema_state[key].copy_(value.detach())
            running_loss += float(loss.item()) * labels.numel()
            seen += labels.numel()
        val_report = _evaluate(model, val_loader, device)
        if swa_model is not None and epoch >= swa_start_epoch:
            swa_model.update_parameters(model)
            if swa_scheduler is not None:
                swa_scheduler.step()
        elif scheduler is not None:
            scheduler.step()
        val_auc = val_report["metrics"].get("auc")
        if val_auc is not None and float(val_auc) > best_auc:
            best_auc = float(val_auc)
            best_epoch = epoch
            best_state_dict = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
        history.append(
            {
                "epoch": epoch,
                "train_loss": running_loss / max(1, seen),
                "val_loss": val_report["loss"],
                "val_metrics": val_report["metrics"],
                "learning_rates": [float(group["lr"]) for group in optimizer.param_groups],
            }
        )
        if early_stopping_patience > 0 and epochs_without_improvement >= early_stopping_patience:
            break

    if best_state_dict is not None:
        model.load_state_dict(best_state_dict)
    if swa_model is not None and swa_start_epoch <= epochs:
        torch.optim.swa_utils.update_bn(train_loader, swa_model, device=device)
        model.load_state_dict(swa_model.module.state_dict())
    elif ema_state is not None:
        model.load_state_dict(ema_state)

    train_report = _evaluate(model, _make_dataloader(train_rows, channels, batch_size, shuffle=False), device)
    val_report = _evaluate(model, val_loader, device)
    run_id = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    run_suffix = f"fold{split_summary.get('fold', fold)}" if formal_training else "smoke"
    checkpoint_path = Path("artifacts/checkpoints") / f"{model_cfg.get('version_prefix', 'roi-convnext-tiny')}_{run_id}_{run_suffix}.pt"
    ensure_dir(checkpoint_path.parent)
    torch.save(
        {
            "state_dict": model.state_dict(),
            "config": config,
            "model_family": model_cfg.get("family", MAINLINE_MODEL_FAMILY),
            "timm_model_name": timm_model_name,
            "channels": channels,
            "classes": ["low", "high"],
            "smoke_training": not formal_training,
            "fold": split_summary.get("fold", fold),
            "best_epoch": best_epoch,
        },
        checkpoint_path,
    )
    report = {
        "run_id": run_id,
        "created_at": datetime.now(UTC).isoformat(),
        "status": "completed",
        "config_path": safe_relative_path(config_path),
        "model_family": model_cfg.get("family", MAINLINE_MODEL_FAMILY),
        "timm_model_name": timm_model_name,
        "model_version_prefix": model_cfg.get("version_prefix", "roi-convnext-tiny"),
        "formal_training": formal_training,
        "device": device,
        "cuda_available": bool(torch.cuda.is_available()),
        "pretrained_requested": pretrained_requested,
        "dataset_csv": safe_relative_path(dataset_csv),
        "split_summary": split_summary,
        "epochs": epochs,
        "fold": split_summary.get("fold", fold),
        "batch_size": batch_size,
        "learning_rate": learning_rate,
        "weight_decay": weight_decay,
        "label_smoothing": label_smoothing,
        "loss": loss_name,
        "focal_gamma": focal_gamma,
        "class_weighting": class_weighting,
        "balanced_sampler": balanced_sampler_enabled,
        "mixup_alpha": mixup_alpha,
        "cutmix_alpha": cutmix_alpha,
        "ema_decay": ema_decay,
        "swa_start_epoch": swa_start_epoch,
        "swa_lr": swa_lr,
        "scheduler": scheduler_name,
        "warmup_epochs": warmup_epochs,
        "early_stopping_patience": early_stopping_patience,
        "best_epoch": best_epoch,
        "best_epoch_auc": best_auc if best_auc >= 0 else None,
        "augmentation": train_cfg.get("augmentation", {}),
        "history": history,
        "train": train_report,
        "validation": val_report,
        "checkpoint_path": safe_relative_path(checkpoint_path),
        "warnings": warnings,
    }
    write_json(output_json, report)
    write_markdown(
        Path(output_json).with_suffix(".md"),
        "ROI Classifier Smoke Training Report",
        {
            "Run": f"run_id={run_id}\ndevice={device}\ncheckpoint={safe_relative_path(checkpoint_path)}",
            "Split": json.dumps(split_summary, ensure_ascii=False, indent=2),
            "Validation Metrics": json.dumps(val_report["metrics"], ensure_ascii=False, indent=2),
            "Warnings": "\n".join(f"- {item}" for item in warnings),
        },
    )
    return report
