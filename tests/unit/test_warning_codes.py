from src.utils.warnings import TERMINAL_STATUSES, warning


def test_visual_warning_is_not_terminal_status():
    assert "visual_warning" not in TERMINAL_STATUSES
    assert warning("visual_evidence_unavailable")["blocking"] is False


def test_full_ct_warning_blocks_direct_classification():
    assert warning("not_roi_input")["blocking"] is True
