"""KPI maths, kept free of models so it can be tested directly."""

from __future__ import annotations

import math
from collections.abc import Iterable


def clamp01(x: float) -> float:
    return min(1.0, max(0.0, x))


def words_score(wer_model: float, wer_real: float, max_worse: float = 0.5) -> float:
    """100 when the clip is as intelligible as the author's twin (or better); 0 at max_worse worse."""
    return 100.0 * clamp01(1.0 - (wer_model - wer_real) / max_worse)


def timbre_score(similarity: float, floor: float, ceiling: float) -> float:
    """100 x clamp((s - floor) / (ceiling - floor), 0, 1)."""
    if ceiling <= floor:
        raise ValueError(f"timbre ceiling {ceiling:.3f} is not above floor {floor:.3f}")
    return 100.0 * clamp01((similarity - floor) / (ceiling - floor))


def stats(values: Iterable[float]) -> dict:
    v = [float(x) for x in values if x is not None and not math.isnan(x)]
    if not v:
        return {"mean": None, "sd": None, "n": 0}
    mean = sum(v) / len(v)
    sd = math.sqrt(sum((x - mean) ** 2 for x in v) / (len(v) - 1)) if len(v) > 1 else 0.0
    return {"mean": round(mean, 4), "sd": round(sd, 4), "n": len(v)}


def rating_to_score(rating: float) -> float:
    """Blind 1-5 rating -> 0-100 (1->0, 2->25, 3->50, 4->75, 5->100)."""
    return 25.0 * (rating - 1.0)


def overall(timbre: float | None, words: float | None, accent: float | None, natural: float | None) -> float | None:
    parts = [timbre, words, accent, natural]
    return None if any(p is None for p in parts) else round(sum(parts) / 4, 1)
