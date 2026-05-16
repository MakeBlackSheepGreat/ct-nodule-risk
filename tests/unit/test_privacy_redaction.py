from src.reports.safety import redact_value
from src.utils.logging import redacted_log_record


def test_privacy_redaction_removes_phi_and_local_paths():
    redacted = redact_value({"PatientName": "Jane", "path": "C:\\Users\\name\\scan.dcm"})
    assert redacted["PatientName"] == "<redacted>"
    assert "<local-path>" in redacted["path"]
    record = redacted_log_record("upload", PatientID="raw-id", filename="roi.png")
    assert record["PatientID"] == "<redacted>"
