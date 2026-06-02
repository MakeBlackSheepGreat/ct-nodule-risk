"""AMP (Automatic Mixed Precision) 兼容层。

PyTorch 2.4+ 使用 torch.amp.GradScaler("cuda", enabled=...)，
PyTorch <2.4 使用 torch.cuda.amp.GradScaler(enabled=...)。
本模块统一入口，让训练代码无需关心版本差异。
"""
from __future__ import annotations

from typing import Any


def make_gradscaler(device: str = "cuda", *, enabled: bool = True, **kwargs: Any):
    """创建 GradScaler，自动适配 PyTorch 版本。

    Parameters
    ----------
    device : str
        "cuda" 或 "cpu"。PyTorch <2.4 忽略此参数（仅支持 CUDA）。
    enabled : bool
        是否启用 AMP。为 False 时返回一个 no-op scaler。
    **kwargs
        透传给 GradScaler 的其他参数（init_scale, growth_factor 等）。
    """
    import torch

    if not enabled:
        return _NoopScaler()

    # PyTorch >= 2.4: torch.amp.GradScaler 接受 device 字符串
    if hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler"):
        try:
            return torch.amp.GradScaler(device, enabled=True, **kwargs)
        except TypeError:
            # PyTorch 1.10–2.3 的 torch.amp.GradScaler 不接受 device 参数
            return torch.amp.GradScaler(enabled=True, **kwargs)

    # PyTorch < 1.10 fallback（理论上不应走到这里）
    if device == "cuda":
        return torch.cuda.amp.GradScaler(enabled=True, **kwargs)

    return _NoopScaler()


class _NoopScaler:
    """AMP 禁用时的占位 scaler，所有方法都是 no-op。"""

    def scale(self, outputs):
        return outputs

    def step(self, optimizer):
        optimizer.step()

    def update(self):
        pass

    def unscale_(self, optimizer):
        pass
