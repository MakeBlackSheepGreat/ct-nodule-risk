import numpy as np
import pytest

from src.models.fusion import (
    fit_logit_stack,
    fuse_member_scores,
    logit_average,
    probability_average,
)


def test_probability_and_logit_fusion_agree_on_uniform_scores():
    scores = [0.2, 0.8]

    assert probability_average(scores, [0.5, 0.5]) == pytest.approx(0.5)
    assert logit_average(scores, [0.5, 0.5]) == pytest.approx(0.5)


def test_logit_stack_fits_and_predicts():
    y_true = [0, 0, 1, 1]
    member_scores = np.asarray(
        [
            [0.10, 0.20],
            [0.20, 0.30],
            [0.70, 0.80],
            [0.80, 0.90],
        ],
        dtype=np.float64,
    )

    fitted = fit_logit_stack(y_true, member_scores, l2_c=1.0)
    assert fitted["method"] == "logit_stack"
    assert len(fitted["coefficients"]) == 2
    score = fuse_member_scores([0.7, 0.8], fitted, None)

    assert 0.5 < score < 1.0
