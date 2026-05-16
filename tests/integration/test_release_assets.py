from pathlib import Path

from scripts.export_demo_assets import export_demo_assets
from src.utils.warnings import DISCLAIMER_TEXT


def test_release_asset_export_writes_manifest(tmp_path: Path):
    payload = export_demo_assets("configs/inference/demo.yml", "data/interim/demo/demo_cases.example.csv", tmp_path)
    assert payload["case_count"] >= 1
    assert payload["disclaimer"] == DISCLAIMER_TEXT
    assert (tmp_path / "demo_assets_manifest.json").exists()
