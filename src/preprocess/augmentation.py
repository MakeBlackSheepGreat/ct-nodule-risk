from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F


@dataclass(frozen=True)
class AugmentationConfig:
    enabled: bool = False
    affine: bool = False
    rotation_degrees: float = 0.0
    translate_px: float = 0.0
    scale_min: float = 1.0
    scale_max: float = 1.0
    intensity: bool = False
    brightness: float = 0.0
    contrast: float = 0.0
    noise_sigma: float = 0.0
    slice_dropout: bool = False
    slice_dropout_prob: float = 0.0


def augmentation_config(config: dict[str, Any] | None) -> AugmentationConfig:
    cfg = config or {}
    return AugmentationConfig(
        enabled=bool(cfg.get("enabled", False)),
        affine=bool(cfg.get("affine", False)),
        rotation_degrees=float(cfg.get("rotation_degrees", 0.0)),
        translate_px=float(cfg.get("translate_px", 0.0)),
        scale_min=float(cfg.get("scale_min", 1.0)),
        scale_max=float(cfg.get("scale_max", 1.0)),
        intensity=bool(cfg.get("intensity", False)),
        brightness=float(cfg.get("brightness", 0.0)),
        contrast=float(cfg.get("contrast", 0.0)),
        noise_sigma=float(cfg.get("noise_sigma", 0.0)),
        slice_dropout=bool(cfg.get("slice_dropout", False)),
        slice_dropout_prob=float(cfg.get("slice_dropout_prob", 0.0)),
    )


def apply_augmentation(image: torch.Tensor, config: AugmentationConfig) -> torch.Tensor:
    if not config.enabled:
        return image
    out = image
    if config.affine:
        out = _apply_affine(out, config)
    if config.intensity:
        out = _apply_intensity(out, config)
    if config.slice_dropout:
        out = _apply_slice_dropout(out, config)
    return torch.clamp(out, 0.0, 1.0)


def _apply_affine(image: torch.Tensor, config: AugmentationConfig) -> torch.Tensor:
    if image.ndim != 3:
        return image
    _, height, width = image.shape
    angle = (torch.rand((), device=image.device) * 2.0 - 1.0) * config.rotation_degrees
    radians = angle * torch.pi / 180.0
    scale = torch.empty((), device=image.device).uniform_(config.scale_min, config.scale_max)
    tx = (torch.rand((), device=image.device) * 2.0 - 1.0) * config.translate_px * 2.0 / max(1, width)
    ty = (torch.rand((), device=image.device) * 2.0 - 1.0) * config.translate_px * 2.0 / max(1, height)
    cos = torch.cos(radians) * scale
    sin = torch.sin(radians) * scale
    theta = torch.stack(
        [
            torch.stack([cos, -sin, tx]),
            torch.stack([sin, cos, ty]),
        ]
    ).unsqueeze(0)
    batch = image.unsqueeze(0)
    grid = F.affine_grid(theta, batch.size(), align_corners=False)
    return F.grid_sample(batch, grid, mode="bilinear", padding_mode="border", align_corners=False).squeeze(0)


def _apply_intensity(image: torch.Tensor, config: AugmentationConfig) -> torch.Tensor:
    out = image
    if config.contrast > 0:
        factor = 1.0 + (torch.rand((), device=image.device) * 2.0 - 1.0) * config.contrast
        mean = out.mean(dim=(-2, -1), keepdim=True)
        out = (out - mean) * factor + mean
    if config.brightness > 0:
        shift = (torch.rand((), device=image.device) * 2.0 - 1.0) * config.brightness
        out = out + shift
    if config.noise_sigma > 0:
        out = out + torch.randn_like(out) * config.noise_sigma
    return out


def _apply_slice_dropout(image: torch.Tensor, config: AugmentationConfig) -> torch.Tensor:
    if image.ndim != 3 or image.shape[0] < 3 or torch.rand(()) >= config.slice_dropout_prob:
        return image
    out = image.clone()
    center = image.shape[0] // 2
    candidates = [index for index in range(image.shape[0]) if index != center]
    drop_index = int(candidates[torch.randint(0, len(candidates), ()).item()])
    source_index = center if drop_index != center else max(0, center - 1)
    out[drop_index] = image[source_index]
    return out
