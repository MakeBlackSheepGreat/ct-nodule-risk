from pathlib import Path

from src.datasets.lidc_annotations import load_series_patient_map, parse_lidc_xml


def test_lidc_xml_parser_preserves_clean_and_uncertain_labels(tmp_path: Path):
    xml_path = tmp_path / "sample.xml"
    xml_path.write_text(
        """<?xml version="1.0" encoding="UTF-8"?>
<LidcReadMessage xmlns="http://www.nih.gov">
  <ResponseHeader>
    <SeriesInstanceUid>series-1</SeriesInstanceUid>
    <StudyInstanceUID>study-1</StudyInstanceUID>
  </ResponseHeader>
  <readingSession>
    <unblindedReadNodule>
      <noduleID>n1</noduleID>
      <characteristics><malignancy>5</malignancy><spiculation>4</spiculation></characteristics>
      <roi>
        <imageZposition>10.0</imageZposition>
        <edgeMap><xCoord>1</xCoord><yCoord>2</yCoord></edgeMap>
        <edgeMap><xCoord>3</xCoord><yCoord>4</yCoord></edgeMap>
      </roi>
    </unblindedReadNodule>
    <unblindedReadNodule>
      <noduleID>n2</noduleID>
      <characteristics><malignancy>3</malignancy></characteristics>
      <roi><imageZposition>11.0</imageZposition></roi>
    </unblindedReadNodule>
  </readingSession>
</LidcReadMessage>
""",
        encoding="utf-8",
    )
    rows = parse_lidc_xml(xml_path, root_dir=tmp_path)
    assert len(rows) == 2
    assert rows[0]["binary_label"] == 1
    assert rows[0]["risk_label_3class"] == "high"
    assert rows[0]["uncertainty_status"] == "clean"
    assert rows[0]["edge_point_count"] == 2
    assert rows[0]["center_x"] == 2.0
    assert rows[1]["binary_label"] is None
    assert rows[1]["risk_label_3class"] == "medium"
    assert rows[1]["uncertainty_status"] == "intermediate"
    assert rows[0]["source_xml"] == "sample.xml"


def test_metadata_patient_id_is_deidentified(tmp_path: Path):
    metadata = tmp_path / "metadata.csv"
    metadata.write_text(
        "PatientID,StudyInstanceUID,SeriesInstanceUID\n"
        "LIDC-IDRI-0001,study-1,series-1\n",
        encoding="utf-8",
    )
    mapping = load_series_patient_map(metadata)
    assert mapping["series-1"]["patient_id"].startswith("lidc_patient_")
    assert mapping["series-1"]["patient_id"] != "LIDC-IDRI-0001"
