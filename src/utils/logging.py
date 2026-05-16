from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from src.reports.safety import redact_value
from src.utils.paths import ensure_dir, safe_relative_path


def redacted_log_record(message: str, **fields: Any) -> dict[str, Any]:
    return {"message": message, **redact_value(fields)}


def write_jsonl_log(path: str | Path, records: list[dict[str, Any]]) -> Path:
    output = Path(path)
    ensure_dir(output.parent)
    lines = []
    for record in records:
        redacted = redact_value(record)
        if "path" in redacted:
            redacted["path"] = safe_relative_path(redacted["path"])
        lines.append(json.dumps(redacted, ensure_ascii=False))
    output.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    return output
