from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from src.metrics.calibration import apply_calibration
from src.models.fusion import fuse_member_scores


class DeterministicFixtureClassifier:
    """Small deterministic classifier used until a trained checkpoint is promoted."""

    def __init__(self, threshold: float = 0.5):
        self.threshold = threshold

    def predict_proba(self, input_path: str | Path, metadata: dict[str, Any] | None = None) -> float:
        p = Path(input_path)
        if p.suffix.lower() in {".png", ".jpg", ".jpeg", ".tif", ".tiff"} and p.exists():
            with Image.open(p) as img:
                arr = np.asarray(img.convert("L"), dtype=np.float32)
            if arr.size == 0:
                return 0.5
            mean = float(arr.mean() / 255.0)
            std = float(arr.std() / 255.0)
            return max(0.0, min(1.0, 0.35 + 0.4 * mean + 0.25 * std))
        return 0.5


class TimmRoiClassifier:
    def __init__(
        self,
        checkpoint_path: str | Path,
        timm_name: str,
        channels: int = 5,
        device_policy: str = "auto",
    ):
        import timm
        import torch

        self.channels = channels
        self.device = "cuda" if device_policy == "auto" and torch.cuda.is_available() else "cpu"
        if device_policy in {"cuda", "cpu"}:
            self.device = device_policy
        checkpoint = torch.load(checkpoint_path, map_location="cpu")
        self.timm_name = checkpoint.get("timm_model_name", timm_name) if isinstance(checkpoint, dict) else timm_name
        self.channels = int(checkpoint.get("channels", channels)) if isinstance(checkpoint, dict) else channels
        state_dict = checkpoint.get("state_dict", checkpoint) if isinstance(checkpoint, dict) else checkpoint
        self.model = timm.create_model(self.timm_name, pretrained=False, in_chans=self.channels, num_classes=2)
        self.model.load_state_dict(state_dict)
        self.model.to(self.device)
        self.model.eval()

    def _load_array(self, input_path: str | Path) -> np.ndarray:
        p = Path(input_path)
        if p.suffix.lower() == ".npz":
            with np.load(p, allow_pickle=False) as data:
                image = np.asarray(data["image"], dtype=np.float32)
        else:
            with Image.open(p) as img:
                arr = np.asarray(img.convert("L"), dtype=np.float32) / 255.0
            image = arr[None, :, :]
        if image.ndim == 2:
            image = image[None, :, :]
        if image.shape[0] < self.channels:
            repeat_count = self.channels - image.shape[0]
            image = np.concatenate([image, np.repeat(image[-1:], repeat_count, axis=0)], axis=0)
        elif image.shape[0] > self.channels:
            start = max(0, (image.shape[0] - self.channels) // 2)
            image = image[start : start + self.channels]
        return image.astype(np.float32)

    def center_slice(self, input_path: str | Path) -> np.ndarray:
        image = self._load_array(input_path)
        visible_channels = image.shape[0] - 1 if image.shape[0] > 5 else image.shape[0]
        center_index = max(0, min(image.shape[0] - 1, visible_channels // 2))
        return image[center_index].astype(np.float32)

    def _load_tensor(self, input_path: str | Path):
        import torch

        image = self._load_array(input_path)
        return torch.from_numpy(image).unsqueeze(0).to(self.device, dtype=torch.float32)

    @staticmethod
    def _center_crop_resize(batch, crop_pct: float):
        import torch.nn.functional as F

        if crop_pct >= 0.999:
            return batch
        _, _, height, width = batch.shape
        crop_height = max(1, int(round(height * crop_pct)))
        crop_width = max(1, int(round(width * crop_pct)))
        top = max(0, (height - crop_height) // 2)
        left = max(0, (width - crop_width) // 2)
        cropped = batch[:, :, top : top + crop_height, left : left + crop_width]
        return F.interpolate(cropped, size=(height, width), mode="bilinear", align_corners=False)

    @classmethod
    def _apply_tta_view(cls, tensor, view: dict[str, Any]):
        transformed = cls._center_crop_resize(tensor, float(view.get("crop_pct", 1.0)))
        name = str(view.get("name", "identity"))
        if name == "identity":
            return transformed
        if name == "hflip":
            return transformed.flip(-1)
        if name == "vflip":
            return transformed.flip(-2)
        raise ValueError(f"Unsupported TTA view: {name}")

    def predict_proba(
        self,
        input_path: str | Path,
        metadata: dict[str, Any] | None = None,
        tta_views: list[dict[str, Any]] | None = None,
    ) -> float:
        import torch

        image = self._load_array(input_path)
        tensor = torch.from_numpy(image).unsqueeze(0).to(self.device)
        views = tta_views or [{"name": "identity", "crop_pct": 1.0}]
        scores: list[float] = []
        with torch.no_grad():
            for view in views:
                logits = self.model(self._apply_tta_view(tensor, view))
                probability = torch.softmax(logits, dim=1)[:, 1]
                scores.append(float(probability.detach().cpu().item()))
        return float(np.mean(scores))

    def explain_gradcam(self, input_path: str | Path, metadata: dict[str, Any] | None = None) -> np.ndarray:
        from src.explain.gradcam import generate_gradcam_map

        tensor = self._load_tensor(input_path)
        return generate_gradcam_map(self.model, tensor, target_category=1)


class TimmRoiEnsembleClassifier:
    def __init__(
        self,
        members: list[dict[str, Any]],
        device_policy: str = "auto",
        tta_views: list[dict[str, Any]] | None = None,
        member_weights: list[float] | None = None,
        fusion: dict[str, Any] | None = None,
    ):
        if not members:
            raise ValueError("At least one model member is required for an ensemble.")
        self.tta_views = tta_views or [{"name": "identity", "crop_pct": 1.0}]
        fusion_weights = (fusion or {}).get("member_weights")
        weight_source = member_weights if member_weights is not None else fusion_weights
        if weight_source is None:
            weights = np.ones(len(members), dtype=np.float64)
        else:
            weights = np.asarray(weight_source, dtype=np.float64)
            if weights.shape[0] != len(members):
                raise ValueError("member_weights must match the number of ensemble members.")
            if np.any(weights < 0.0):
                raise ValueError("member_weights must be non-negative.")
            if float(weights.sum()) <= 0.0:
                raise ValueError("member_weights must sum to a positive value.")
        self.member_weights = weights / weights.sum()
        self.fusion = fusion or {"method": "probability_average"}
        self.members = [
            TimmRoiClassifier(
                checkpoint_path=member["checkpoint_path"],
                timm_name=member["timm_name"],
                channels=int(member.get("channels", member.get("input_channels", 5))),
                device_policy=device_policy,
            )
            for member in members
        ]
        self.device = self.members[0].device

    def predict_proba(self, input_path: str | Path, metadata: dict[str, Any] | None = None) -> float:
        scores = [member.predict_proba(input_path, metadata, self.tta_views) for member in self.members]
        return float(fuse_member_scores(scores, self.fusion, self.member_weights.tolist()))

    def center_slice(self, input_path: str | Path) -> np.ndarray:
        return self.members[0].center_slice(input_path)

    def explain_gradcam(self, input_path: str | Path, metadata: dict[str, Any] | None = None) -> np.ndarray:
        index = int(np.argmax(self.member_weights))
        return self.members[index].explain_gradcam(input_path, metadata)

class CalibratedClassifier:
    def __init__(self, classifier, calibration: dict[str, Any] | None = None):
        self.classifier = classifier
        self.calibration = calibration or {}
        self.device = getattr(classifier, "device", "cpu")

    def predict_proba(self, input_path: str | Path, metadata: dict[str, Any] | None = None) -> float:
        score = float(self.classifier.predict_proba(input_path, metadata))
        return float(apply_calibration([score], self.calibration)[0])

    def center_slice(self, input_path: str | Path) -> np.ndarray:
        if not hasattr(self.classifier, "center_slice"):
            raise RuntimeError("classifier does not expose a center slice for visualization")
        return self.classifier.center_slice(input_path)

    def explain_gradcam(self, input_path: str | Path, metadata: dict[str, Any] | None = None) -> np.ndarray:
        if not hasattr(self.classifier, "explain_gradcam"):
            raise RuntimeError("classifier does not support Grad-CAM")
        return self.classifier.explain_gradcam(input_path, metadata)


def _with_calibration(classifier, runtime: dict[str, Any]):
    calibration = runtime.get("calibration") or {}
    if not calibration or calibration.get("method", "identity") in {"", "none", "identity"}:
        return classifier
    return CalibratedClassifier(classifier, calibration)


def load_classifier(config: dict[str, Any]):
    runtime = config.get("runtime", {})
    family = runtime.get("model_family", "deterministic_fixture")
    threshold = float(runtime.get("threshold", 0.5))
    if family == "deterministic_fixture":
        return _with_calibration(DeterministicFixtureClassifier(threshold=threshold), runtime)
    members = runtime.get("model_members") or runtime.get("members") or []
    valid_members = [
        member
        for member in members
        if member.get("checkpoint_path") and member.get("timm_name") and Path(member["checkpoint_path"]).exists()
    ]
    if valid_members:
        return _with_calibration(
            TimmRoiEnsembleClassifier(
                members=valid_members,
                device_policy=str(runtime.get("device_policy", "auto")),
                tta_views=runtime.get("tta_views"),
                member_weights=runtime.get("member_weights"),
                fusion=runtime.get("fusion"),
            ),
            runtime,
        )
    checkpoint_path = runtime.get("checkpoint_path")
    timm_name = runtime.get("timm_name")
    if checkpoint_path and timm_name and Path(checkpoint_path).exists():
        return _with_calibration(
            TimmRoiClassifier(
                checkpoint_path=checkpoint_path,
                timm_name=timm_name,
                channels=int(runtime.get("input_channels", runtime.get("channels", 5))),
                device_policy=str(runtime.get("device_policy", "auto")),
            ),
            runtime,
        )
    return _with_calibration(DeterministicFixtureClassifier(threshold=threshold), runtime)
