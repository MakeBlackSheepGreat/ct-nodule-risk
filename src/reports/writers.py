from __future__ import annotations

import csv
import json
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from src.reports.safety import redact_value
from src.utils.paths import ensure_dir


def write_json(path: str | Path, payload: dict[str, Any]) -> Path:
    p = Path(path)
    ensure_dir(p.parent)
    p.write_text(json.dumps(redact_value(payload), ensure_ascii=False, indent=2), encoding="utf-8")
    return p


def write_markdown(path: str | Path, title: str, sections: dict[str, str]) -> Path:
    p = Path(path)
    ensure_dir(p.parent)
    body = [f"# {title}", ""]
    for heading, content in sections.items():
        body.extend([f"## {heading}", "", content, ""])
    p.write_text("\n".join(body), encoding="utf-8")
    return p


def write_csv(path: str | Path, rows: Iterable[dict[str, Any]], fieldnames: list[str]) -> Path:
    p = Path(path)
    ensure_dir(p.parent)
    with p.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: redact_value(row.get(k, "")) for k in fieldnames})
    return p
