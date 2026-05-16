from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def write_curve_placeholder(path: str | Path, title: str) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(f"# {title}\n\nCurve generation requires matplotlib in the full environment.\n", encoding="utf-8")
    return p


def write_curve_json(path: str | Path, title: str, points: list[dict[str, Any]]) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    payload = {"title": title, "point_count": len(points), "points": points}
    p.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return p
