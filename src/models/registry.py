from __future__ import annotations

from pathlib import Path
from typing import Any

SUPPORTED_MODEL_FAMILIES = {
    "deterministic_fixture",
    "radiomics_logreg",
    "roi_2p5d_resnet18",
    "roi_2p5d_convnext_tiny",
    "roi_2p5d_convnext_small",
    "roi_2p5d_convnext_small_segmask",
    "roi_2p5d_convnext_small_fb",
    "roi_2p5d_convnext_femto",
    "roi_2p5d_convnext_tiny_fb",
    "roi_2p5d_swin_tiny",
    "roi_3d_cnn",
    "roi_3d_monai_resnet18",
    "roi_3d_medicalnet_resnet18",
}


def validate_model_family(name: str) -> None:
    if name not in SUPPORTED_MODEL_FAMILIES:
        raise ValueError(f"Unsupported model family: {name}")


def checkpoint_status(config: dict[str, Any]) -> dict[str, Any]:
    runtime = config.get("runtime", {})
    members = runtime.get("model_members") or runtime.get("members") or []
    if members:
        statuses = []
        for member in members:
            path = member.get("checkpoint_path")
            exists = bool(path) and Path(path).exists()
            statuses.append(
                {
                    "id": member.get("id"),
                    "path": str(path) if path else None,
                    "available": exists,
                    "reason": None if exists else "checkpoint missing",
                }
            )
        missing = [item for item in statuses if not item["available"]]
        return {
            "available": not missing,
            "path": None,
            "member_count": len(statuses),
            "members": statuses,
            "reason": None if not missing else "one or more checkpoints missing",
        }
    path = runtime.get("checkpoint_path") or config.get("model", {}).get("checkpoint_path")
    if not path:
        return {"available": False, "path": None, "reason": "checkpoint not configured"}
    p = Path(path)
    return {"available": p.exists(), "path": str(p), "reason": None if p.exists() else "checkpoint missing"}
