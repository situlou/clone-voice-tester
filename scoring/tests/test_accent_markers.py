from cvt_scoring import accent_markers as am


def test_parse_markers():
    got = am.parse_markers("Esta:s_final;porque:rl;bad;x:unknown")
    assert got == [am.Marker("Esta", "s_final"), am.Marker("porque", "rl")]


def test_align_marks_dropped_sounds():
    expected = ["a", "n", "t", "e", "s"]
    assert am.align(expected, ["a", "n", "t", "e"]) == ["a", "n", "t", "e", None]
    assert am.align(expected, ["a", "n", "t", "e", "h"]) == ["a", "n", "t", "e", "h"]


def test_targets():
    assert am.target_index(["p", "o", "ɾ", "k", "e"], "rl") == 2
    assert am.target_index(["o", "s", "p", "i", "t", "a", "l"], "rl") == 6
    assert am.target_index(["p", "e", "s", "k", "a", "ð", "o"], "d_inter") == 5
    assert am.target_index(["m", "e", "ð", "i", "θ", "i", "n", "a"], "z_c") == 4
    assert am.target_index(["l", "i", "m", "o", "n"], "n_final") == 4
    assert am.target_index(["k", "a", "s", "a"], "s_final") is None
    assert am.target_index(["e", "s", "t", "a"], "s_final") == 1          # syllable-final, not word-final
    assert am.target_index(["m", "i", "z", "m", "o"], "s_final") == 2
    assert am.target_index(["k", "w", "a", "n", "t", "o"], "n_final") == 3


def test_labels_and_caribbean():
    assert am.label("s_final", None) == "0"
    assert am.label("s_final", "h") == "h"
    assert am.label("rl", "l") == "l"
    assert am.is_caribbean("rl", "ɾ", "l")
    assert not am.is_caribbean("rl", "ɾ", "r")
    assert am.is_caribbean("z_c", "θ", "s")


def test_match_score_ignores_unknown():
    clip = [{"label": "s"}, {"label": "0"}, {"label": None}]
    twin = [{"label": "s"}, {"label": "h"}, {"label": "s"}]
    assert am.match_score(clip, twin) == 50.0


def test_feature_score_counts_only_the_authors_features():
    twin = [{"label": "0", "caribbean": True}, {"label": "s", "caribbean": False}, {"label": "l", "caribbean": True}]
    standard = [{"label": "s", "caribbean": False}, {"label": "s", "caribbean": False}, {"label": "r", "caribbean": False}]
    caribbean = [{"label": "h", "caribbean": True}, {"label": "s", "caribbean": False}, {"label": "l", "caribbean": True}]
    assert am.feature_score(standard, twin) == 0.0      # standard speech is not rewarded
    assert am.feature_score(caribbean, twin) == 100.0   # "h" for a dropped s still counts as Caribbean
    assert am.feature_score(standard, [{"label": "s", "caribbean": False}] * 3) is None
