from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any

from src.utils.config import load_yaml


def count_files(root: Path, patterns: tuple[str, ...]) -> dict[str, int]:
    counts: Counter[str] = Counter()
    if not root.exists():
        return {}
    for pattern in patterns:
        counts[pattern] = sum(1 for _ in root.rglob(pattern))
    return dict(counts)


def inspect_dataset_roots(config_path: str | Path) -> dict[str, Any]:
    config = load_yaml(config_path)
    datasets = config.get("datasets", {})
    lidc_root = Path(datasets.get("lidc_idri_root", "LIDC-IDRI"))
    lndb_root = Path(datasets.get("lndb_root", "LDNb"))
    return {
        "datasets": {
            "LIDC-IDRI": {
                "root": str(lidc_root),
                "exists": lidc_root.exists(),
                "role": "train",
                "counts": count_files(lidc_root, ("*.dcm", "*.xml", "*.csv", "*.xls", "*.xlsx")),
                "release_status": "local_raw_data_not_for_commit",
            },
            "LDNb": {
                "root": str(lndb_root),
                "exists": lndb_root.exists(),
                "role": "external_test",
                "counts": count_files(lndb_root, ("*.mhd", "*.raw", "*.npy", "*.csv")),
                "release_status": "local_raw_data_not_for_commit",
            },
        }
    }
