from pathlib import Path

import pytest

from src.models import classifier


class FakeMemberClassifier:
    calls = []
    next_scores = []

    def __init__(self, checkpoint_path, timm_name, channels=5, device_policy="auto"):
        self.device = "cpu"
        self.score = self.next_scores.pop(0)

    def predict_proba(self, input_path, metadata=None, tta_views=None):
        self.calls.append({"input_path": str(input_path), "tta_views": tta_views})
        return self.score


def test_ensemble_classifier_averages_members_and_passes_tta(monkeypatch):
    FakeMemberClassifier.calls = []
    FakeMemberClassifier.next_scores = [0.2, 0.8]
    monkeypatch.setattr(classifier, "TimmRoiClassifier", FakeMemberClassifier)
    tta_views = [{"name": "identity", "crop_pct": 0.9}, {"name": "hflip", "crop_pct": 1.0}]
    ensemble = classifier.TimmRoiEnsembleClassifier(
        members=[
            {"checkpoint_path": "a.pt", "timm_name": "convnext_small.fb_in1k", "channels": 5},
            {"checkpoint_path": "b.pt", "timm_name": "convnext_small.fb_in1k", "channels": 5},
        ],
        tta_views=tta_views,
    )

    assert ensemble.predict_proba(Path("sample.npz")) == 0.5
    assert len(FakeMemberClassifier.calls) == 2
    assert all(call["tta_views"] == tta_views for call in FakeMemberClassifier.calls)


def test_ensemble_classifier_respects_member_weights(monkeypatch):
    FakeMemberClassifier.calls = []
    FakeMemberClassifier.next_scores = [0.2, 0.8]
    monkeypatch.setattr(classifier, "TimmRoiClassifier", FakeMemberClassifier)
    ensemble = classifier.TimmRoiEnsembleClassifier(
        members=[
            {"checkpoint_path": "a.pt", "timm_name": "convnext_small.fb_in1k", "channels": 5},
            {"checkpoint_path": "b.pt", "timm_name": "convnext_small.fb_in1k", "channels": 5},
        ],
        member_weights=[0.25, 0.75],
    )

    assert ensemble.predict_proba(Path("sample.npz")) == pytest.approx(0.65)


def test_ensemble_classifier_supports_logit_average_fusion(monkeypatch):
    FakeMemberClassifier.calls = []
    FakeMemberClassifier.next_scores = [0.2, 0.8]
    monkeypatch.setattr(classifier, "TimmRoiClassifier", FakeMemberClassifier)
    ensemble = classifier.TimmRoiEnsembleClassifier(
        members=[
            {"checkpoint_path": "a.pt", "timm_name": "convnext_small.fb_in1k", "channels": 5},
            {"checkpoint_path": "b.pt", "timm_name": "convnext_small.fb_in1k", "channels": 5},
        ],
        fusion={"method": "logit_average"},
    )

    assert ensemble.predict_proba(Path("sample.npz")) == pytest.approx(0.5)


def test_load_classifier_prefers_existing_model_members(monkeypatch, tmp_path):
    first = tmp_path / "fold0.pt"
    second = tmp_path / "fold1.pt"
    first.write_bytes(b"x")
    second.write_bytes(b"x")
    captured = {}

    class FakeEnsemble:
        def __init__(self, members, device_policy="auto", tta_views=None, member_weights=None, fusion=None):
            captured["members"] = members
            captured["device_policy"] = device_policy
            captured["tta_views"] = tta_views
            captured["member_weights"] = member_weights
            captured["fusion"] = fusion

    monkeypatch.setattr(classifier, "TimmRoiEnsembleClassifier", FakeEnsemble)
    result = classifier.load_classifier(
        {
            "runtime": {
                "model_family": "roi_2p5d_convnext_small",
                "device_policy": "cpu",
                "tta_views": [{"name": "identity", "crop_pct": 1.0}],
                "model_members": [
                    {"checkpoint_path": str(first), "timm_name": "convnext_small.fb_in1k", "channels": 5},
                    {"checkpoint_path": str(second), "timm_name": "convnext_small.fb_in1k", "channels": 5},
                ],
                "member_weights": [0.25, 0.75],
                "fusion": {"method": "logit_average"},
            }
        }
    )

    assert isinstance(result, FakeEnsemble)
    assert len(captured["members"]) == 2
    assert captured["device_policy"] == "cpu"
    assert captured["tta_views"] == [{"name": "identity", "crop_pct": 1.0}]
    assert captured["member_weights"] == [0.25, 0.75]
    assert captured["fusion"] == {"method": "logit_average"}


def test_calibrated_classifier_wraps_probability():
    class Base:
        device = "cpu"

        def predict_proba(self, input_path, metadata=None):
            return 0.5

    wrapped = classifier.CalibratedClassifier(Base(), {"method": "platt", "a": 2.0, "b": 1.0})
    assert wrapped.predict_proba("x.npz") > 0.5
