from pathlib import Path

from src.engine.inference import CTNoduleInferenceService
from src.reports.single_case import build_single_case_report, write_single_case_report
from src.utils.warnings import DISCLAIMER_TEXT


def test_single_case_report_schema(tmp_path: Path):
    service = CTNoduleInferenceService.from_config("configs/inference/demo.yml")
    result = service.diagnose("tests/fixtures/roi_example.png").to_dict()
    report = build_single_case_report(result)
    assert report["case_id"] == "roi_example"
    assert report["model_version"] == service.model_version
    assert report["disclaimer"] == DISCLAIMER_TEXT
    path = write_single_case_report(result, tmp_path)
    assert Path(path).exists()
