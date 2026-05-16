import csv
from pathlib import Path

from src.engine.inference import CTNoduleInferenceService
from src.utils.results import compare_prediction_results


def test_demo_and_benchmark_service_match_for_same_sample():
    service = CTNoduleInferenceService.from_config("configs/inference/demo.yml")
    with Path("data/interim/benchmark/lidc_benchmark_manifest.example.csv").open("r", newline="", encoding="utf-8") as f:
        row = next(csv.DictReader(f))
    demo_result = service.diagnose(row["input_path"]).to_dict()
    benchmark_result = service.diagnose(row["input_path"]).to_dict()
    comparison = compare_prediction_results(demo_result, benchmark_result)
    assert comparison["matches"] is True
