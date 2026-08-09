import pytest

from taad_ecg.risk import HIGH_THRESHOLD, LOW_THRESHOLD, classify_score


@pytest.mark.parametrize(
    ("score", "expected"),
    [
        (0.0, "Low model-score tier"),
        (LOW_THRESHOLD - 1e-8, "Low model-score tier"),
        (LOW_THRESHOLD, "Intermediate model-score tier"),
        (HIGH_THRESHOLD - 1e-8, "Intermediate model-score tier"),
        (HIGH_THRESHOLD, "High model-score tier"),
        (1.0, "High model-score tier"),
    ],
)
def test_fixed_tiers(score, expected):
    assert classify_score(score).name == expected


@pytest.mark.parametrize("score", [-0.01, 1.01])
def test_invalid_score(score):
    with pytest.raises(ValueError):
        classify_score(score)

