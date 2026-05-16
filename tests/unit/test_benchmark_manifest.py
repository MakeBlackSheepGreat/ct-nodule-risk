from pathlib import Path

from src.datasets.benchmark_manifest import read_manifest


def test_read_manifest(tmp_path: Path):
    p = tmp_path / "manifest.csv"
    p.write_text("case_id,input_path,input_type,label\nc1,x.png,roi_image,1\n", encoding="utf-8")
    rows, info = read_manifest(p)
    assert rows[0]["case_id"] == "c1"
    assert info["label_availability"] == "binary"
    assert info["formal_metrics_allowed"] is False
    assert info["metrics_blocked_reason"]


def test_read_manifest_allows_metrics_after_leakage_gate(tmp_path: Path):
    p = tmp_path / "manifest.csv"
    p.write_text(
        "case_id,input_path,input_type,label,leakage_checked,leakage_detected\n"
        "c1,x.png,roi_image,1,true,false\n",
        encoding="utf-8",
    )
    _, info = read_manifest(p)
    assert info["label_availability"] == "binary"
    assert info["formal_metrics_allowed"] is True


def test_example_manifest_is_smoke_and_has_twenty_rows():
    rows, info = read_manifest("data/interim/benchmark/lidc_benchmark_manifest.example.csv")
    assert len(rows) >= 20
    assert info["benchmark_mode"] == "smoke"
    assert info["formal_metrics_allowed"] is False
    assert "not formal" in info["metrics_blocked_reason"]
