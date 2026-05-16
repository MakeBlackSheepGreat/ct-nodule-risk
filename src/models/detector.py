from __future__ import annotations

from pathlib import Path


class DetectorNotEnabled(RuntimeError):
    pass


def detect_candidates(_volume_path: str | Path):
    raise DetectorNotEnabled("Full CT candidate detection is not enabled in the MVP runtime.")
