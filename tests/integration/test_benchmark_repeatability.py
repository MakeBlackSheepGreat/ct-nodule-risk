import csv
from pathlib import Path

from PIL import Image

from src.engine.benchmark import evaluate_manifest


def _prediction_rows(path: str | Path) -> list[dict[str, str]]:
    with Path(path).open("r", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def test_benchmark_repeatability_sample_order_and_scores(tmp_path: Path):
    image = tmp_path / "roi.png"
    Image.new("L", (64, 64), 128).save(image)
    manifest = tmp_path / "manifest.csv"
    manifest.write_text(
        "case_id,patient_id,nodule_id,input_path,input_type,label,leakage_checked,leakage_detected\n"
        f"c1,p1,n1,{image.as_posix()},roi_image,1,true,false\n"
        f"c2,p2,n2,{image.as_posix()},roi_image,0,true,false\n",
        encoding="utf-8",
    )
    first = evaluate_manifest("configs/inference/demo.yml", manifest, tmp_path / "benchmark_a.json")
    second = evaluate_manifest("configs/inference/demo.yml", manifest, tmp_path / "benchmark_b.json")
    rows_a = _prediction_rows(first["prediction_csv"])
    rows_b = _prediction_rows(second["prediction_csv"])
    assert [row["case_id"] for row in rows_a] == [row["case_id"] for row in rows_b]
    assert [row["risk_category"] for row in rows_a] == [row["risk_category"] for row in rows_b]
    scores_a = [float(row["risk_probability"]) for row in rows_a]
    scores_b = [float(row["risk_probability"]) for row in rows_b]
    assert scores_a == scores_b
    assert first["metrics"] == second["metrics"]
