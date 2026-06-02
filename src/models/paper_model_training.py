from __future__ import annotations

import csv
import math
import random
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from src.metrics.classification import binary_metrics, pr_curve_points, roc_curve_points
from src.models.roi_classifier_training import _split_rows
from src.reports.writers import write_json, write_markdown
from src.utils.amp import make_gradscaler
from src.utils.paths import ensure_dir, safe_relative_path


@dataclass(frozen=True)
class RouteSpec:
    route_id: str
    title: str
    paper_route: str
    task: str
    model_family: str
    input_kind: str
    exactness: str
    epochs: int
    batch_size: int
    learning_rate: float
    backbone_learning_rate: float | None
    weight_decay: float
    warmup_epochs: int
    gradient_accumulation_steps: int
    amp: bool
    seed: int
    fold: int
    output_dir: Path
    checkpoint_dir: Path
    dataset_csv: Path
    pretrained_weights: Path | None = None


def load_rows(dataset_csv: str | Path) -> list[dict[str, Any]]:
    with Path(dataset_csv).open("r", newline="", encoding="utf-8") as f:
        rows = [dict(row) for row in csv.DictReader(f)]
    clean = [row for row in rows if row.get("label") in {"0", "1"} and Path(row.get("input_path", "")).exists()]
    if len(clean) < 4:
        raise ValueError(f"Need at least 4 labeled samples for training: {dataset_csv}")
    if len({row["label"] for row in clean}) < 2:
        raise ValueError(f"Need both binary labels for training: {dataset_csv}")
    return clean


def weak_mask_like(image: np.ndarray) -> np.ndarray:
    if image.ndim == 3:
        _, height, width = image.shape
        yy, xx = np.ogrid[:height, :width]
        radius_y = max(4, height // 5)
        radius_x = max(4, width // 5)
        mask2d = (((yy - height // 2) / radius_y) ** 2 + ((xx - width // 2) / radius_x) ** 2 <= 1).astype(np.float32)
        return np.broadcast_to(mask2d, image.shape).copy()
    if image.ndim == 4:
        _, depth, height, width = image.shape
        zz, yy, xx = np.ogrid[:depth, :height, :width]
        radius_z = max(2, depth // 4)
        radius_y = max(4, height // 5)
        radius_x = max(4, width // 5)
        mask3d = (
            ((zz - depth // 2) / radius_z) ** 2
            + ((yy - height // 2) / radius_y) ** 2
            + ((xx - width // 2) / radius_x) ** 2
            <= 1
        ).astype(np.float32)
        return mask3d[None, ...]
    raise ValueError(f"Unsupported image shape for weak mask: {image.shape}")


class PaperRouteDataset:
    def __init__(self, rows: list[dict[str, Any]], input_kind: str, task: str):
        self.rows = rows
        self.input_kind = input_kind
        self.task = task

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int):
        import torch

        row = self.rows[index]
        with np.load(row["input_path"], allow_pickle=False) as data:
            image = np.asarray(data["image"], dtype=np.float32)
            loaded_mask = np.asarray(data["mask"], dtype=np.float32) if "mask" in data else None
        if image.ndim == 2:
            image = image[None, :, :]
        if self.input_kind == "roi_3d" and image.ndim == 3:
            image = image[None, :, :, :]
        if self.input_kind == "roi_2p5d" and self.task in {"mask_enhanced_classification_2d", "detection_proxy"}:
            image = np.concatenate([image, weak_mask_like(image[:1])], axis=0).astype(np.float32)
        if loaded_mask is None:
            mask = weak_mask_like(image).astype(np.float32)
        else:
            mask = loaded_mask.astype(np.float32)
            if mask.ndim == image.ndim - 1:
                mask = mask[None, ...]
            if mask.shape != image.shape:
                raise ValueError(f"mask shape {mask.shape} does not match image shape {image.shape}")
        return (
            torch.from_numpy(image),
            torch.tensor(int(row["label"]), dtype=torch.long),
            torch.from_numpy(mask),
        )


def make_loader(rows: list[dict[str, Any]], spec: RouteSpec, shuffle: bool):
    import torch

    return torch.utils.data.DataLoader(
        PaperRouteDataset(rows, spec.input_kind, spec.task),
        batch_size=spec.batch_size,
        shuffle=shuffle,
        num_workers=0,
        pin_memory=torch.cuda.is_available(),
    )


class SEBlock2D:
    def __init__(self, channels: int):
        import torch

        self.module = torch.nn.Sequential(
            torch.nn.AdaptiveAvgPool2d(1),
            torch.nn.Conv2d(channels, max(4, channels // 4), 1),
            torch.nn.ReLU(inplace=True),
            torch.nn.Conv2d(max(4, channels // 4), channels, 1),
            torch.nn.Sigmoid(),
        )

    def __call__(self, x):
        return x * self.module(x)


def conv_block_2d(in_channels: int, out_channels: int, kernel_size: int = 3):
    import torch

    padding = kernel_size // 2
    return torch.nn.Sequential(
        torch.nn.Conv2d(in_channels, out_channels, kernel_size, padding=padding, bias=False),
        torch.nn.BatchNorm2d(out_channels),
        torch.nn.ReLU(inplace=True),
    )


def conv_block_3d(in_channels: int, out_channels: int, kernel_size: int = 3, groups: int = 1):
    import torch

    padding = kernel_size // 2
    return torch.nn.Sequential(
        torch.nn.Conv3d(in_channels, out_channels, kernel_size, padding=padding, groups=groups, bias=False),
        torch.nn.BatchNorm3d(out_channels),
        torch.nn.ReLU(inplace=True),
    )


class SimpleCNN2D:
    def __init__(self, in_channels: int, width: int = 24):
        import torch

        self.module = torch.nn.Sequential(
            conv_block_2d(in_channels, width),
            torch.nn.MaxPool2d(2),
            conv_block_2d(width, width * 2),
            torch.nn.MaxPool2d(2),
            conv_block_2d(width * 2, width * 4),
            torch.nn.AdaptiveAvgPool2d(1),
            torch.nn.Flatten(),
            torch.nn.Linear(width * 4, 2),
        )

    def __call__(self, x):
        return self.module(x)


class MultiScaleCNN2D:
    def __init__(self, in_channels: int, width: int = 16):
        import torch

        self.branches = torch.nn.ModuleList(
            [
                conv_block_2d(in_channels, width, 3),
                conv_block_2d(in_channels, width, 5),
                conv_block_2d(in_channels, width, 7),
            ]
        )
        self.head = torch.nn.Sequential(
            conv_block_2d(width * 3, width * 4),
            torch.nn.AdaptiveAvgPool2d(1),
            torch.nn.Flatten(),
            torch.nn.Linear(width * 4, 2),
        )

    def __call__(self, x):
        import torch

        return self.head(torch.cat([branch(x) for branch in self.branches], dim=1))


class AttentionCNN2D:
    def __init__(self, in_channels: int, width: int = 24):
        import torch

        self.features = torch.nn.Sequential(conv_block_2d(in_channels, width), conv_block_2d(width, width * 2))
        self.channel_gate = torch.nn.Sequential(
            torch.nn.AdaptiveAvgPool2d(1),
            torch.nn.Conv2d(width * 2, width, 1),
            torch.nn.ReLU(inplace=True),
            torch.nn.Conv2d(width, width * 2, 1),
            torch.nn.Sigmoid(),
        )
        self.spatial_gate = torch.nn.Sequential(torch.nn.Conv2d(width * 2, 1, 1), torch.nn.Sigmoid())
        self.head = torch.nn.Sequential(
            torch.nn.AdaptiveAvgPool2d(1),
            torch.nn.Flatten(),
            torch.nn.Linear(width * 2, 2),
        )

    def __call__(self, x):
        z = self.features(x)
        z = z * self.channel_gate(z) * self.spatial_gate(z)
        return self.head(z)


class LungDxFormerLite:
    def __init__(self, in_channels: int, width: int = 32, tokens: int = 49):
        import torch

        self.stem = torch.nn.Sequential(conv_block_2d(in_channels, width), torch.nn.MaxPool2d(2), conv_block_2d(width, width))
        encoder_layer = torch.nn.TransformerEncoderLayer(d_model=width, nhead=4, dim_feedforward=width * 4, batch_first=True)
        self.encoder = torch.nn.TransformerEncoder(encoder_layer, num_layers=1)
        self.pool = torch.nn.AdaptiveAvgPool2d(int(math.sqrt(tokens)))
        self.head = torch.nn.Linear(width, 2)

    def __call__(self, x):
        z = self.stem(x)
        z = self.pool(z).flatten(2).transpose(1, 2)
        z = self.encoder(z).mean(dim=1)
        return self.head(z)


class FocalNeXtLite:
    def __init__(self, in_channels: int, width: int = 24):
        import torch

        self.stem = conv_block_2d(in_channels, width)
        self.depthwise = torch.nn.Sequential(
            torch.nn.Conv2d(width, width, 7, padding=3, groups=width, bias=False),
            torch.nn.BatchNorm2d(width),
            torch.nn.GELU(),
            torch.nn.Conv2d(width, width * 2, 1),
            torch.nn.GELU(),
        )
        self.focal_gate = torch.nn.Sequential(torch.nn.Conv2d(width * 2, width * 2, 1), torch.nn.Sigmoid())
        self.head = torch.nn.Sequential(torch.nn.AdaptiveAvgPool2d(1), torch.nn.Flatten(), torch.nn.Linear(width * 2, 2))

    def __call__(self, x):
        z = self.depthwise(self.stem(x))
        return self.head(z * self.focal_gate(z))


class MIFNetLite:
    def __init__(self, in_channels: int, width: int = 16):
        import torch

        self.path_a = conv_block_2d(in_channels, width, 3)
        self.path_b = conv_block_2d(in_channels, width, 5)
        self.fuse1 = conv_block_2d(width * 2, width * 2, 1)
        self.path_c = conv_block_2d(width * 2, width * 2, 3)
        self.fuse2 = conv_block_2d(width * 4, width * 4, 1)
        self.head = torch.nn.Sequential(torch.nn.AdaptiveAvgPool2d(1), torch.nn.Flatten(), torch.nn.Linear(width * 4, 2))

    def __call__(self, x):
        import torch

        z1 = self.fuse1(torch.cat([self.path_a(x), self.path_b(x)], dim=1))
        z2 = self.path_c(z1)
        return self.head(self.fuse2(torch.cat([z1, z2], dim=1)))


class MCATLite:
    def __init__(self, in_channels: int, width: int = 24):
        self.features = conv_block_2d(in_channels * 3, width)
        self.attn_features = conv_block_2d(width, width * 2)
        self.attn_gate = conv_block_2d(width * 2, width * 2, 1)
        import torch

        self.head = torch.nn.Sequential(torch.nn.AdaptiveAvgPool2d(1), torch.nn.Flatten(), torch.nn.Linear(width * 2, 2))

    def __call__(self, x):
        import torch

        low = (x > 0.33).float() * x
        high = (x > 0.66).float() * x
        z = self.attn_features(self.features(torch.cat([x, low, high], dim=1)))
        return self.head(z * torch.sigmoid(self.attn_gate(z)))


class SimpleCNN3D:
    def __init__(self, in_channels: int = 1, width: int = 12):
        import torch

        self.module = torch.nn.Sequential(
            conv_block_3d(in_channels, width),
            torch.nn.MaxPool3d(2),
            conv_block_3d(width, width * 2),
            torch.nn.MaxPool3d(2),
            conv_block_3d(width * 2, width * 4),
            torch.nn.AdaptiveAvgPool3d(1),
            torch.nn.Flatten(),
            torch.nn.Linear(width * 4, 2),
        )

    def __call__(self, x):
        return self.module(x)


class M3NetLite:
    def __init__(self, in_channels: int = 1, width: int = 8):
        import torch

        self.local = conv_block_3d(in_channels, width)
        self.meso = conv_block_3d(in_channels, width)
        self.macro = conv_block_3d(in_channels, width)
        self.head = torch.nn.Sequential(
            conv_block_3d(width * 3, width * 4),
            torch.nn.AdaptiveAvgPool3d(1),
            torch.nn.Flatten(),
            torch.nn.Linear(width * 4, 2),
        )

    def __call__(self, x):
        import torch
        import torch.nn.functional as F

        local = self.local(x)
        meso = F.interpolate(self.meso(F.avg_pool3d(x, 2)), size=local.shape[2:], mode="trilinear", align_corners=False)
        macro = F.interpolate(self.macro(F.avg_pool3d(x, 4)), size=local.shape[2:], mode="trilinear", align_corners=False)
        return self.head(torch.cat([local, meso, macro], dim=1))


class GCWIRLite:
    def __init__(self, in_channels: int = 1, width: int = 12):
        import torch

        self.stem = conv_block_3d(in_channels, width)
        self.wide = conv_block_3d(width, width, kernel_size=5, groups=1)
        self.coord_gate = torch.nn.Sequential(
            torch.nn.AdaptiveAvgPool3d(1),
            torch.nn.Conv3d(width, width, 1),
            torch.nn.Sigmoid(),
        )
        self.head = torch.nn.Sequential(torch.nn.AdaptiveAvgPool3d(1), torch.nn.Flatten(), torch.nn.Linear(width, 2))

    def __call__(self, x):
        z = self.wide(self.stem(x))
        return self.head(z * self.coord_gate(z))


class LNMSNetLite:
    def __init__(self, in_channels: int = 1, width: int = 8):
        import torch

        self.encoder = torch.nn.Sequential(conv_block_3d(in_channels, width), conv_block_3d(width, width * 2))
        self.cls_head = torch.nn.Sequential(torch.nn.AdaptiveAvgPool3d(1), torch.nn.Flatten(), torch.nn.Linear(width * 2, 2))
        self.seg_head = torch.nn.Conv3d(width * 2, 1, 1)

    def __call__(self, x):
        z = self.encoder(x)
        return self.cls_head(z), self.seg_head(z)


class SegProxy3D:
    def __init__(self, in_channels: int = 1, width: int = 8):
        import torch

        self.net = torch.nn.Sequential(
            conv_block_3d(in_channels, width),
            conv_block_3d(width, width),
            torch.nn.Conv3d(width, 1, 1),
        )

    def __call__(self, x):
        return self.net(x)


class UpsampleSeg3D:
    def __init__(self, in_channels: int = 1, width: int = 8):
        import torch

        self.net = torch.nn.Sequential(
            conv_block_3d(in_channels, width),
            conv_block_3d(width, width),
            torch.nn.Conv3d(width, 1, 1),
        )

    def __call__(self, x):
        return self.net(x)


def build_model(spec: RouteSpec, sample_shape: tuple[int, ...]):
    in_channels = sample_shape[0]
    if spec.model_family == "lungdxformer_lite":
        model = LungDxFormerLite(in_channels)
    elif spec.model_family == "ma_swint_proxy":
        model = LungDxFormerLite(in_channels)
    elif spec.model_family == "multi_attention_2d":
        model = AttentionCNN2D(in_channels)
    elif spec.model_family == "mcnn_2d":
        model = MultiScaleCNN2D(in_channels)
    elif spec.model_family == "focalnext_lite":
        model = FocalNeXtLite(in_channels)
    elif spec.model_family == "maemc_lite":
        model = SimpleCNN2D(in_channels)
    elif spec.model_family == "mifnet_2d":
        model = MIFNetLite(in_channels)
    elif spec.model_family == "mcat_lite":
        model = MCATLite(in_channels)
    elif spec.model_family == "m3net_lite":
        model = M3NetLite(in_channels)
    elif spec.model_family == "gc_wir_lite":
        model = GCWIRLite(in_channels)
    elif spec.model_family == "monai_resnet18":
        from monai.networks.nets import resnet18

        model = resnet18(spatial_dims=3, n_input_channels=in_channels, num_classes=2)
    elif spec.model_family == "monai_densenet121":
        from monai.networks.nets import DenseNet121

        model = DenseNet121(spatial_dims=3, in_channels=in_channels, out_channels=2, init_features=32, growth_rate=16)
    elif spec.model_family == "medicalnet_resnet18":
        from monai.networks.nets import resnet18

        model = resnet18(spatial_dims=3, n_input_channels=in_channels, num_classes=2)
    elif spec.model_family == "lnmsnet_lite":
        model = LNMSNetLite(in_channels)
    elif spec.model_family == "segresnet_roi":
        from monai.networks.nets import SegResNet

        model = SegResNet(spatial_dims=3, in_channels=in_channels, out_channels=1, init_filters=8, num_groups=8)
    elif spec.model_family == "segresnet_proxy":
        model = UpsampleSeg3D(in_channels)
    else:
        raise ValueError(f"Unsupported paper route model: {spec.model_family}")
    return _as_module(model)


def maybe_load_pretrained_weights(model, spec: RouteSpec) -> list[str]:
    import torch

    warnings: list[str] = []
    if not spec.pretrained_weights:
        return warnings
    if not spec.pretrained_weights.exists():
        raise FileNotFoundError(f"pretrained weights not found: {spec.pretrained_weights}")
    checkpoint = torch.load(spec.pretrained_weights, map_location="cpu")
    state_dict = checkpoint.get("state_dict", checkpoint) if isinstance(checkpoint, dict) else checkpoint
    cleaned = {str(key).replace("module.", ""): value for key, value in state_dict.items()}
    missing, unexpected = model.load_state_dict(cleaned, strict=False)
    warnings.append(
        f"pretrained_loaded_missing={len(missing)}_unexpected={len(unexpected)}"
    )
    return warnings


def _as_module(obj):
    import torch

    if isinstance(obj, torch.nn.Module):
        return obj

    class Wrapper(torch.nn.Module):
        def __init__(self, wrapped):
            super().__init__()
            for key, value in wrapped.__dict__.items():
                if hasattr(value, "__class__"):
                    setattr(self, key, value)

        def forward(self, *args, **kwargs):
            return obj(*args, **kwargs)

    return Wrapper(obj)


def dice_score(logits, mask) -> float:
    import torch
    import torch.nn.functional as F

    resized = F.interpolate(mask, size=logits.shape[2:], mode="nearest")
    pred = (torch.sigmoid(logits) >= 0.5).float()
    inter = (pred * resized).sum()
    den = pred.sum() + resized.sum()
    return float(((2 * inter + 1e-6) / (den + 1e-6)).detach().cpu())


def _task_is_segmentation(task: str) -> bool:
    return task in {"segmentation_proxy_3d", "segmentation_3d"}


def _score_from_validation(validation: dict[str, Any], task: str) -> float:
    metrics = validation.get("metrics") if isinstance(validation.get("metrics"), dict) else {}
    auc = metrics.get("auc") if isinstance(metrics, dict) else None
    dice = validation.get("dice")
    if task == "multitask_3d":
        auc_score = float(auc) if auc is not None else 0.0
        dice_score_value = float(dice) if dice is not None else 0.0
        return 0.7 * auc_score + 0.3 * dice_score_value
    if _task_is_segmentation(task):
        return float(dice) if dice is not None else -1.0
    return float(auc) if auc is not None else -1.0


def _threshold_warnings(metrics: dict[str, Any], task: str) -> list[str]:
    if _task_is_segmentation(task):
        return []
    warnings: list[str] = []
    sensitivity = metrics.get("sensitivity")
    specificity = metrics.get("specificity")
    if sensitivity == 0 or specificity == 0:
        warnings.append("fixed_0p5_threshold_collapsed_one_class")
    if metrics.get("auc") is None:
        warnings.append("auc_unavailable_single_class_validation_or_metric_error")
    return warnings


def evaluate_classification(model, loader, device: str, task: str) -> dict[str, Any]:
    import torch
    import torch.nn.functional as F

    model.eval()
    y_true: list[int] = []
    y_score: list[float] = []
    losses: list[float] = []
    dice_values: list[float] = []
    with torch.no_grad():
        for images, labels, masks in loader:
            images = images.to(device)
            labels = labels.to(device)
            masks = masks.to(device)
            output = model(images)
            if isinstance(output, tuple):
                logits, seg_logits = output
                seg_target = F.interpolate(masks, size=seg_logits.shape[2:], mode="nearest")
                loss = F.cross_entropy(logits, labels) + F.binary_cross_entropy_with_logits(seg_logits, seg_target)
                dice_values.append(dice_score(seg_logits, masks))
            elif _task_is_segmentation(task):
                seg_logits = output
                seg_target = F.interpolate(masks, size=seg_logits.shape[2:], mode="nearest")
                loss = F.binary_cross_entropy_with_logits(seg_logits, seg_target)
                dice_values.append(dice_score(seg_logits, masks))
                logits = torch.zeros((labels.shape[0], 2), device=device)
            else:
                logits = output
                loss = F.cross_entropy(logits, labels)
            probabilities = torch.softmax(logits, dim=1)[:, 1]
            y_true.extend(int(item) for item in labels.cpu().tolist())
            y_score.extend(float(item) for item in probabilities.cpu().tolist())
            losses.append(float(loss.detach().cpu()))
    metrics = binary_metrics(y_true, y_score, threshold=0.5) if not _task_is_segmentation(task) else {}
    return {
        "loss": float(np.mean(losses)) if losses else None,
        "metrics": metrics,
        "sample_count": len(y_true),
        "dice": float(np.mean(dice_values)) if dice_values else None,
        "proxy_dice": float(np.mean(dice_values)) if dice_values else None,
        "roc_curve": roc_curve_points(y_true, y_score) if not _task_is_segmentation(task) else [],
        "pr_curve": pr_curve_points(y_true, y_score) if not _task_is_segmentation(task) else [],
        "threshold_warnings": _threshold_warnings(metrics, task) if not _task_is_segmentation(task) else [],
    }


def train_paper_route(spec: RouteSpec) -> dict[str, Any]:
    import torch
    import torch.nn.functional as F

    random.seed(spec.seed)
    np.random.seed(spec.seed)
    torch.manual_seed(spec.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(spec.seed)
    rows = load_rows(spec.dataset_csv)
    train_rows, val_rows, split_summary = _split_rows(rows, fold=spec.fold, val_fraction=0.3, seed=spec.seed)
    train_loader = make_loader(train_rows, spec, shuffle=True)
    val_loader = make_loader(val_rows, spec, shuffle=False)
    sample_image, _, _ = train_loader.dataset[0]
    model = build_model(spec, tuple(sample_image.shape))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    warnings = _route_warnings(spec)
    warnings.extend(maybe_load_pretrained_weights(model, spec))
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=spec.learning_rate, weight_decay=spec.weight_decay)
    total_epochs = max(1, spec.epochs)

    def lr_lambda(epoch_index: int) -> float:
        if spec.warmup_epochs > 0 and epoch_index < spec.warmup_epochs:
            return float(epoch_index + 1) / float(spec.warmup_epochs)
        progress = (epoch_index - spec.warmup_epochs + 1) / max(1, total_epochs - spec.warmup_epochs)
        return 0.5 * (1.0 + math.cos(math.pi * min(1.0, max(0.0, progress))))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)
    scaler = make_gradscaler("cuda", enabled=spec.amp and device == "cuda")
    history: list[dict[str, Any]] = []
    best_score = -1.0
    best_epoch = 0
    best_validation: dict[str, Any] | None = None
    best_checkpoint_path = spec.checkpoint_dir / f"{spec.route_id}_best_fold{spec.fold}.pt"
    ensure_dir(best_checkpoint_path.parent)
    for epoch in range(1, spec.epochs + 1):
        model.train()
        losses: list[float] = []
        optimizer.zero_grad(set_to_none=True)
        for step, (images, labels, masks) in enumerate(train_loader, start=1):
            images = images.to(device)
            labels = labels.to(device)
            masks = masks.to(device)
            with torch.amp.autocast("cuda", enabled=spec.amp and device == "cuda"):
                output = model(images)
                if isinstance(output, tuple):
                    logits, seg_logits = output
                    seg_target = F.interpolate(masks, size=seg_logits.shape[2:], mode="nearest")
                    loss = F.cross_entropy(logits, labels) + F.binary_cross_entropy_with_logits(seg_logits, seg_target)
                elif _task_is_segmentation(spec.task):
                    seg_logits = output
                    seg_target = F.interpolate(masks, size=seg_logits.shape[2:], mode="nearest")
                    loss = F.binary_cross_entropy_with_logits(seg_logits, seg_target)
                else:
                    loss = F.cross_entropy(output, labels)
                scaled_loss = loss / max(1, spec.gradient_accumulation_steps)
            scaler.scale(scaled_loss).backward()
            if step % spec.gradient_accumulation_steps == 0 or step == len(train_loader):
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
            losses.append(float(loss.detach().cpu()))
        val_report = evaluate_classification(model, val_loader, device, spec.task)
        current_score = _score_from_validation(val_report, spec.task)
        if current_score > best_score:
            best_score = current_score
            best_epoch = epoch
            best_validation = val_report
            torch.save(
                {
                    "state_dict": model.state_dict(),
                    "route_id": spec.route_id,
                    "model_family": spec.model_family,
                    "paper_route": spec.paper_route,
                    "fold": spec.fold,
                    "input_kind": spec.input_kind,
                    "task": spec.task,
                    "best_epoch": best_epoch,
                    "best_score": best_score,
                },
                best_checkpoint_path,
            )
        history.append(
            {
                "epoch": epoch,
                "train_loss": float(np.mean(losses)) if losses else None,
                "validation": val_report,
                "selection_score": current_score,
                "learning_rate": optimizer.param_groups[0]["lr"],
            }
        )
        scheduler.step()
    validation = best_validation or evaluate_classification(model, val_loader, device, spec.task)
    run_id = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    checkpoint_path = spec.checkpoint_dir / f"{spec.route_id}_{run_id}_fold{spec.fold}.pt"
    ensure_dir(checkpoint_path.parent)
    torch.save(
        {
            "state_dict": model.state_dict(),
            "route_id": spec.route_id,
            "model_family": spec.model_family,
            "paper_route": spec.paper_route,
            "fold": spec.fold,
            "input_kind": spec.input_kind,
            "task": spec.task,
        },
        checkpoint_path,
    )
    return {
        "route_id": spec.route_id,
        "title": spec.title,
        "paper_route": spec.paper_route,
        "model_family": spec.model_family,
        "task": spec.task,
        "input_kind": spec.input_kind,
        "exactness": spec.exactness,
        "status": "completed",
        "created_at": datetime.now(UTC).isoformat(),
        "fold": spec.fold,
        "epochs": spec.epochs,
        "batch_size": spec.batch_size,
        "learning_rate": spec.learning_rate,
        "weight_decay": spec.weight_decay,
        "warmup_epochs": spec.warmup_epochs,
        "gradient_accumulation_steps": spec.gradient_accumulation_steps,
        "device": device,
        "dataset_csv": safe_relative_path(spec.dataset_csv),
        "split_summary": split_summary,
        "history": history,
        "validation": validation,
        "best_epoch": best_epoch,
        "best_score": best_score,
        "best_checkpoint_path": safe_relative_path(best_checkpoint_path),
        "checkpoint_path": safe_relative_path(checkpoint_path),
        "warnings": warnings + validation.get("threshold_warnings", []),
    }


def _route_warnings(spec: RouteSpec) -> list[str]:
    warnings = ["internal_lidc_fold0_not_external_lndb"]
    if "proxy" in spec.exactness or "fallback" in spec.exactness:
        warnings.append("not_exact_paper_reproduction")
    if "weak_mask" in spec.exactness or spec.task in {"detection_proxy"}:
        warnings.append("weak_mask_proxy_not_manual_segmentation_label")
    if spec.task in {"multitask_3d", "segmentation_3d"}:
        warnings.append("uses_lidc_contour_derived_roi_mask_not_full_ct_manual_segmentation")
    return warnings


def write_route_report(path: str | Path, report: dict[str, Any]) -> None:
    write_json(path, report)
    metrics = report.get("validation", {}).get("metrics", {}) or {}
    metric_lines = "\n".join(f"- {key}: {value}" for key, value in metrics.items()) or "- none"
    extra = []
    if report.get("validation", {}).get("proxy_dice") is not None:
        extra.append(f"- proxy_dice: {report['validation']['proxy_dice']}")
    if report.get("best_epoch"):
        extra.append(f"- best_epoch: {report['best_epoch']}")
        extra.append(f"- best_score: {report.get('best_score')}")
        extra.append(f"- best_checkpoint_path: {report.get('best_checkpoint_path')}")
    if report.get("failure_reason"):
        extra.append(f"- failure_reason: {report['failure_reason']}")
    write_markdown(
        Path(path).with_suffix(".md"),
        f"{report.get('title', report.get('route_id'))} Fold 0 Report",
        {
            "Status": f"status={report.get('status')}\nroute_id={report.get('route_id')}\nmodel_family={report.get('model_family')}",
            "Metrics": metric_lines,
            "Extra": "\n".join(extra) or "- none",
            "Warnings": "\n".join(f"- {item}" for item in report.get("warnings", [])) or "- none",
        },
    )
