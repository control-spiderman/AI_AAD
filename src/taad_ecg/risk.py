"""Fixed validation-derived score tiers reported in the manuscript."""

from dataclasses import asdict, dataclass

LOW_THRESHOLD = 0.0462
HIGH_THRESHOLD = 0.4275


@dataclass(frozen=True)
class ScoreTier:
    name: str
    color: str
    lower_bound: float
    upper_bound: float | None

    def to_dict(self) -> dict[str, str | float | None]:
        return asdict(self)


def classify_score(score: float) -> ScoreTier:
    """Map a raw model score to the prespecified three-tier scheme."""
    score = float(score)
    if not 0.0 <= score <= 1.0:
        raise ValueError("Model score must be between 0 and 1.")
    if score < LOW_THRESHOLD:
        return ScoreTier("Low model-score tier", "#147D64", 0.0, LOW_THRESHOLD)
    if score < HIGH_THRESHOLD:
        return ScoreTier(
            "Intermediate model-score tier",
            "#B86B00",
            LOW_THRESHOLD,
            HIGH_THRESHOLD,
        )
    return ScoreTier("High model-score tier", "#B42318", HIGH_THRESHOLD, None)

