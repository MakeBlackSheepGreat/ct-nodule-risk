from __future__ import annotations

import argparse
import importlib
import json
import os
import platform
import sys
from datetime import UTC, datetime
from pathlib import Path

from src.reports.writers import write_json

EXPECTED_CONDA_ENV = "PN-RISK"
DEPENDENCIES = ["numpy", "pandas", "yaml", "PIL", "sklearn"]
OPTIONAL_DEPENDENCIES = ["torch", "torchvision", "SimpleITK", "pydicom", "radiomics", "gradio", "timm"]


def import_status(name: str) -> dict[str, object]:
    try:
        module = importlib.import_module(name)
        return {"available": True, "version": getattr(module, "__version__", "unknown")}
    except Exception as exc:
        return {"available": False, "error": str(exc)}


def detected_conda_env() -> dict[str, object]:
    conda_env_var = os.environ.get("CONDA_DEFAULT_ENV", "")
    prefix_name = Path(sys.prefix).name
    executable = Path(sys.executable)
    matches = conda_env_var == EXPECTED_CONDA_ENV or prefix_name == EXPECTED_CONDA_ENV
    return {
        "conda_env": conda_env_var or prefix_name,
        "conda_env_var": conda_env_var,
        "active_prefix": str(Path(sys.prefix)),
        "active_prefix_name": prefix_name,
        "python_executable": str(executable),
        "conda_env_matches": matches,
        "environment_warning": "" if matches else f"activate conda env {EXPECTED_CONDA_ENV}",
    }


def snapshot() -> dict[str, object]:
    deps = {name: import_status(name) for name in DEPENDENCIES + OPTIONAL_DEPENDENCIES}
    torch_info = deps.get("torch", {})
    cuda_available = False
    if torch_info.get("available"):
        import torch

        cuda_available = bool(torch.cuda.is_available())
    env = detected_conda_env()
    return {
        "python_version": sys.version,
        "platform": platform.platform(),
        "expected_conda_env": EXPECTED_CONDA_ENV,
        **env,
        "dependencies": deps,
        "torch": torch_info,
        "cuda_available": cuda_available,
        "device_summary": "cuda" if cuda_available else "cpu",
        "created_at": datetime.now(UTC).isoformat(),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--strict", action="store_true", help="Fail on PN-RISK mismatch and missing full runtime deps.")
    args = parser.parse_args()
    report = snapshot()
    write_json("artifacts/reports/env_snapshot.json", report)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    missing_required = [name for name in DEPENDENCIES if not report["dependencies"][name]["available"]]
    missing_optional = [name for name in OPTIONAL_DEPENDENCIES if not report["dependencies"][name]["available"]]
    if missing_required:
        return 1
    if args.strict and (not report["conda_env_matches"] or missing_optional):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
