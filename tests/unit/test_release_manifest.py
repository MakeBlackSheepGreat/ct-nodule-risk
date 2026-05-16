from scripts.make_release_manifest import REQUIRED_RELEASE_SECTIONS, build_release_manifest


def test_release_manifest_has_required_sections():
    manifest = build_release_manifest(
        "configs/inference/demo.yml",
        "artifacts/reports/lidc_benchmark.json",
        "artifacts/reports/env_snapshot.json",
        "artifacts/release/demo_assets/demo_assets_manifest.json",
    )
    for section in REQUIRED_RELEASE_SECTIONS:
        assert section in manifest
    assert "LIDC-IDRI/" in manifest["excluded_files"]
