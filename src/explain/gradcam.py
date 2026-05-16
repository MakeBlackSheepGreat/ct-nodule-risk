from __future__ import annotations

from typing import Any

import numpy as np


def resolve_gradcam_target_layer(model: Any) -> Any | None:
    for name in ("stages", "features", "layer4", "blocks", "conv_head", "backbone"):
        layer = getattr(model, name, None)
        if layer is None:
            continue
        if name == "backbone":
            nested = resolve_gradcam_target_layer(layer)
            if nested is not None:
                return nested
        try:
            return layer[-1] if hasattr(layer, "__getitem__") and len(layer) > 0 else layer
        except TypeError:
            return layer
    return None


def generate_gradcam_map(
    model: Any,
    input_tensor: Any,
    *,
    target_layer: Any | None = None,
    target_category: int = 1,
) -> np.ndarray:
    try:
        import pytorch_grad_cam
        import torch
    except Exception:
        return _native_gradcam(
            model,
            input_tensor,
            target_layer=target_layer,
            target_category=target_category,
        )

    target_layer = target_layer or resolve_gradcam_target_layer(model)
    if target_layer is None:
        raise RuntimeError("could not resolve a Grad-CAM target layer for this classifier")

    was_training = bool(getattr(model, "training", False))
    model.eval()
    try:
        from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

        targets = [ClassifierOutputTarget(target_category)]
    except Exception:  # pragma: no cover - old pytorch-grad-cam compatibility
        targets = None

    cam = pytorch_grad_cam.GradCAM(model=model, target_layers=[target_layer])
    with torch.enable_grad():
        grayscale = cam(input_tensor=input_tensor, targets=targets)
    if was_training:
        model.train()
    if grayscale is None or len(grayscale) == 0:
        raise RuntimeError("Grad-CAM returned no map")
    heatmap = np.asarray(grayscale[0], dtype=np.float32)
    heatmap = heatmap - float(heatmap.min())
    denom = float(heatmap.max()) if float(heatmap.max()) > 0 else 1.0
    return (heatmap / denom).astype(np.float32)


def _native_gradcam(
    model: Any,
    input_tensor: Any,
    *,
    target_layer: Any | None = None,
    target_category: int = 1,
) -> np.ndarray:
    import torch
    import torch.nn.functional as F

    target_layer = target_layer or resolve_gradcam_target_layer(model)
    if target_layer is None:
        raise RuntimeError("could not resolve a Grad-CAM target layer for this classifier")

    activations: list[Any] = []
    gradients: list[Any] = []

    def forward_hook(_module, _inputs, output):
        tensor = output[0] if isinstance(output, (tuple, list)) else output
        activations.append(tensor)

    def backward_hook(_module, _grad_input, grad_output):
        tensor = grad_output[0] if isinstance(grad_output, (tuple, list)) else grad_output
        gradients.append(tensor)

    forward_handle = target_layer.register_forward_hook(forward_hook)
    backward_handle = target_layer.register_full_backward_hook(backward_hook)
    was_training = bool(getattr(model, "training", False))
    try:
        model.eval()
        tensor = input_tensor.detach().clone().requires_grad_(True)
        model.zero_grad(set_to_none=True)
        logits = model(tensor)
        score = logits[:, int(target_category)].sum()
        score.backward()
        if not activations or not gradients:
            raise RuntimeError("native Grad-CAM hooks did not capture activations and gradients")
        activation = activations[-1]
        gradient = gradients[-1]
        if activation.ndim != 4 or gradient.ndim != 4:
            raise RuntimeError(f"native Grad-CAM expects 4D features, got {tuple(activation.shape)}")
        if activation.shape[1] != gradient.shape[1] and activation.shape[-1] == gradient.shape[-1]:
            activation = activation.permute(0, 3, 1, 2).contiguous()
            gradient = gradient.permute(0, 3, 1, 2).contiguous()
        weights = gradient.mean(dim=(2, 3), keepdim=True)
        cam = torch.relu((weights * activation).sum(dim=1, keepdim=True))
        cam = F.interpolate(cam, size=tuple(tensor.shape[-2:]), mode="bilinear", align_corners=False)
        heatmap = cam[0, 0].detach().float().cpu().numpy()
    finally:
        forward_handle.remove()
        backward_handle.remove()
        if was_training:
            model.train()
    heatmap = heatmap - float(heatmap.min())
    denom = float(heatmap.max()) if float(heatmap.max()) > 0 else 1.0
    return (heatmap / denom).astype(np.float32)
