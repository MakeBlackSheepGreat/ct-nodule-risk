from pathlib import Path

from PIL import Image

from src.engine.benchmark import evaluate_manifest


def test_fixture_benchmark_run(tmp_path: Path):
    image = tmp_path / "roi.png"
    Image.new("L", (64, 64), 128).save(image)
    manifest = tmp_path / "manifest.csv"
    manifest.write_text(
        f"case_id,patient_id,nodule_id,input_path,input_type,label,uncertainty_status\nc1,p1,n1,{image.as_posix()},roi_image,1,clean\n",
        encoding="utf-8",
    )
    output = tmp_path / "benchmark.json"
    report = evaluate_manifest("configs/inference/demo.yml", manifest, output)
    assert output.exists()
    assert Path(report["prediction_csv"]).exists()
    assert report["failure_summary"]["failed_count"] == 0
