from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np


class DoubleConv2D:
    def __new__(cls, in_channels: int, out_channels: int):
        import torch

        return torch.nn.Sequential(
            torch.nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            torch.nn.BatchNorm2d(out_channels),
            torch.nn.ReLU(inplace=True),
            torch.nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            torch.nn.BatchNorm2d(out_channels),
            torch.nn.ReLU(inplace=True),
        )


class RoiUNet2p5D:
    def __init__(self, in_channels: int = 5, base_channels: int = 24):
        import torch

        class _Model(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                c = int(base_channels)
                self.enc1 = DoubleConv2D(in_channels, c)
                self.enc2 = DoubleConv2D(c, c * 2)
                self.enc3 = DoubleConv2D(c * 2, c * 4)
                self.enc4 = DoubleConv2D(c * 4, c * 8)
                self.pool = torch.nn.MaxPool2d(2)
                self.bottleneck = DoubleConv2D(c * 8, c * 16)
                self.up4 = torch.nn.ConvTranspose2d(c * 16, c * 8, kernel_size=2, stride=2)
                self.dec4 = DoubleConv2D(c * 16, c * 8)
                self.up3 = torch.nn.ConvTranspose2d(c * 8, c * 4, kernel_size=2, stride=2)
                self.dec3 = DoubleConv2D(c * 8, c * 4)
                self.up2 = torch.nn.ConvTranspose2d(c * 4, c * 2, kernel_size=2, stride=2)
                self.dec2 = DoubleConv2D(c * 4, c * 2)
                self.up1 = torch.nn.ConvTranspose2d(c * 2, c, kernel_size=2, stride=2)
                self.dec1 = DoubleConv2D(c * 2, c)
                self.head = torch.nn.Conv2d(c, 1, kernel_size=1)

            def forward(self, x):
                e1 = self.enc1(x)
                e2 = self.enc2(self.pool(e1))
                e3 = self.enc3(self.pool(e2))
                e4 = self.enc4(self.pool(e3))
                b = self.bottleneck(self.pool(e4))
                d4 = self.dec4(torch.cat([self.up4(b), e4], dim=1))
                d3 = self.dec3(torch.cat([self.up3(d4), e3], dim=1))
                d2 = self.dec2(torch.cat([self.up2(d3), e2], dim=1))
                d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))
                return self.head(d1)

        self.module = _Model()

    def __getattr__(self, name: str):
        return getattr(self.module, name)


def create_roi_segmenter(in_channels: int = 5, base_channels: int = 24):
    return RoiUNet2p5D(in_channels=in_channels, base_channels=base_channels).module


def select_mask_center_slice(mask: np.ndarray) -> int:
    mask3d = np.asarray(mask)
    if mask3d.ndim == 4:
        mask3d = mask3d[0]
    if mask3d.ndim != 3:
        raise ValueError(f"mask must be D,H,W or 1,D,H,W, got {mask.shape}")
    per_slice = mask3d.reshape(mask3d.shape[0], -1).sum(axis=1)
    if float(per_slice.max()) <= 0:
        return mask3d.shape[0] // 2
    indices = np.flatnonzero(per_slice > 0)
    weights = per_slice[indices].astype(np.float64)
    return int(round(float(np.average(indices, weights=weights))))


def extract_2p5d_slice_stack(
    volume: np.ndarray,
    mask: np.ndarray,
    *,
    channels: int = 5,
    z_index: int | None = None,
) -> tuple[np.ndarray, np.ndarray, int]:
    image = np.asarray(volume, dtype=np.float32)
    target = np.asarray(mask, dtype=np.float32)
    if image.ndim == 4:
        image = image[0]
    if target.ndim == 4:
        target = target[0]
    if image.ndim != 3 or target.ndim != 3:
        raise ValueError(f"image and mask must be 3D after channel squeeze, got {image.shape}, {target.shape}")
    if image.shape != target.shape:
        raise ValueError(f"image and mask shapes differ: {image.shape} vs {target.shape}")
    center = select_mask_center_slice(target) if z_index is None else int(z_index)
    offsets = [index - channels // 2 for index in range(channels)]
    stack = []
    for offset in offsets:
        z = min(max(center + offset, 0), image.shape[0] - 1)
        stack.append(image[z])
    center_mask = target[center][None, ...]
    return np.stack(stack, axis=0).astype(np.float32), center_mask.astype(np.float32), center


@dataclass
class RoiSegmenterPredictor:
    checkpoint_path: str | Path
    in_channels: int = 5
    base_channels: int = 24
    image_size: int = 128
    device_policy: str = "auto"
    threshold: float = 0.5

    def __post_init__(self) -> None:
        import torch

        self.device = "cuda" if self.device_policy == "auto" and torch.cuda.is_available() else "cpu"
        if self.device_policy in {"cuda", "cpu"}:
            self.device = self.device_policy
        state = torch.load(self.checkpoint_path, map_location="cpu")
        self.in_channels = int(state.get("in_channels", self.in_channels)) if isinstance(state, dict) else self.in_channels
        self.base_channels = int(state.get("base_channels", self.base_channels)) if isinstance(state, dict) else self.base_channels
        self.model = create_roi_segmenter(self.in_channels, self.base_channels)
        state_dict = state.get("state_dict", state) if isinstance(state, dict) else state
        self.model.load_state_dict(state_dict)
        self.model.to(self.device)
        self.model.eval()

    def _resize_stack(self, stack: np.ndarray, size: int):
        import torch
        import torch.nn.functional as F

        tensor = torch.from_numpy(stack.astype(np.float32)).unsqueeze(0)
        if tensor.shape[-2:] != (size, size):
            tensor = F.interpolate(tensor, size=(size, size), mode="bilinear", align_corners=False)
        return tensor

    def predict_mask(self, roi_npz_path: str | Path) -> np.ndarray:
        import torch
        import torch.nn.functional as F

        with np.load(roi_npz_path, allow_pickle=False) as data:
            image = np.asarray(data["image"], dtype=np.float32)
            if image.ndim == 4:
                image = image[0]
            if image.ndim == 3:
                stack = image
            elif image.ndim == 2:
                stack = image[None, ...]
            else:
                raise ValueError(f"unsupported ROI image shape: {image.shape}")
        if stack.shape[0] < self.in_channels:
            stack = np.concatenate([stack, np.repeat(stack[-1:], self.in_channels - stack.shape[0], axis=0)], axis=0)
        elif stack.shape[0] > self.in_channels:
            start = max(0, (stack.shape[0] - self.in_channels) // 2)
            stack = stack[start : start + self.in_channels]
        original_size = tuple(stack.shape[-2:])
        tensor = self._resize_stack(stack, self.image_size).to(self.device)
        with torch.no_grad():
            logits = self.model(tensor)
            probability = torch.sigmoid(logits)
            if probability.shape[-2:] != original_size:
                probability = F.interpolate(probability, size=original_size, mode="bilinear", align_corners=False)
        return probability[0, 0].detach().cpu().numpy().astype(np.float32)


def load_roi_segmenter(config: dict[str, Any]) -> RoiSegmenterPredictor | None:
    runtime = config.get("runtime", {})
    checkpoint = runtime.get("segmenter_checkpoint")
    if not checkpoint or not Path(checkpoint).exists():
        return None
    return RoiSegmenterPredictor(
        checkpoint_path=checkpoint,
        in_channels=int(runtime.get("segmenter_input_channels", runtime.get("input_channels", 5))),
        base_channels=int(runtime.get("segmenter_base_channels", 24)),
        image_size=int(runtime.get("segmenter_image_size", 128)),
        device_policy=str(runtime.get("device_policy", "auto")),
        threshold=float(runtime.get("segmenter_threshold", 0.5)),
    )
