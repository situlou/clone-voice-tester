import pytest
from cvt_scoring import kpi


@pytest.mark.parametrize(("d", "expected"), [(-0.1, 100.0), (0.0, 100.0), (0.25, 50.0), (0.5, 0.0), (0.9, 0.0)])
def test_words_score(d, expected):
    assert kpi.words_score(0.1 + d, 0.1) == pytest.approx(expected)


def test_timbre_anchors_and_clamp():
    assert kpi.timbre_score(0.8, floor=0.2, ceiling=0.8) == pytest.approx(100)
    assert kpi.timbre_score(0.5, floor=0.2, ceiling=0.8) == pytest.approx(50)
    assert kpi.timbre_score(0.1, floor=0.2, ceiling=0.8) == 0
    assert kpi.timbre_score(0.95, floor=0.2, ceiling=0.8) == 100
    with pytest.raises(ValueError):
        kpi.timbre_score(0.5, floor=0.6, ceiling=0.6)


def test_overall_needs_all_four():
    assert kpi.overall(80, 90, 70, 60) == 75.0
    assert kpi.overall(80, 90, None, 60) is None


def test_rating_map():
    assert [kpi.rating_to_score(r) for r in (1, 2, 3, 4, 5)] == [0, 25, 50, 75, 100]


def test_stats():
    assert kpi.stats([1, 2, 3]) == {"mean": 2.0, "sd": 1.0, "n": 3}
    assert kpi.stats([]) == {"mean": None, "sd": None, "n": 0}
