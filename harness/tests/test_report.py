"""README and RESULTS.md generation from small result fixtures."""

import json
from types import SimpleNamespace

import pytest

from cvt import report as rp

README = "".join(f"<!-- cvt:{n}:start -->\nold\n<!-- cvt:{n}:end -->\nkeep {n}\n"
                 for n in ("results", "excluded", "system"))


def _st(mean):
    return {"mean": mean, "sd": 1.0, "n": 8}


def _write(folder, name, data, version="v"):
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"{name}.json").write_text(json.dumps({"benchmark_version": version, **data}), encoding="utf-8")


def _model(results, mid, timbre, words, accent, natural):
    f = results / "v" / mid
    _write(f, "run", {"status": "ok", "backend_requested": "rocm", "rtf_median": 0.5, "peak_vram_mb": 2048})
    _write(f, "scores", {"kpi": {"timbre": _st(timbre), "words": _st(words)},
                         "timbre": {"similarity": {"ecapa": _st(0.7), "wavlm": _st(0.9)}},
                         "words": {"wer": _st(0.1), "cer": _st(0.1)},
                         "accent_markers": {"status": "ok", "features": _st(10)},
                         "naturalness_utmos": {"model": _st(3)}})
    dims = {d: {**_st(3), "score": s, "broken_rate": 0.0}
            for d, s in (("accent", accent), ("natural", natural)) if s is not None}
    _write(f, "ratings", {"dimensions": dims})


@pytest.fixture
def repo(tmp_path):
    (tmp_path / "README.md").write_text(README, encoding="utf-8")
    results = tmp_path / "results"
    _model(results, "a", 80, 80, 40, 80)
    _model(results, "b", 80, 80, 60, 60)
    _model(results, "c", 99, 99, 99, None)
    _write(results / "v" / "x", "status", {"name": "X", "stage": "desk", "status": "excluded", "reason": "NOT_SPANISH",
                                           "evidence_quote": "a | b", "checked": "2026-12-01"})
    return tmp_path, results


MODELS = [SimpleNamespace(id=i, name=i.upper(), spec={"licence": "MIT"}) for i in "abc"]


def test_table_ranking_ties_and_missing_kpi(repo):
    root, results = repo
    rp.report("v", MODELS, results, root)
    text = (root / "README.md").read_text(encoding="utf-8")
    rows = [line for line in text.splitlines() if "| rocm |" in line]
    assert rows == [
        "| 1 | B | ok | 70.0 | 80.0 | 80.0 | 60.0 | 60.0 | rocm | 0.50 | 2.0 GB | MIT | no |",  # tie: better accent
        "| 2 | A | ok | 70.0 | 80.0 | 80.0 | 40.0 | 80.0 | rocm | 0.50 | 2.0 GB | MIT | no |",
        "| – | C | ok | not run | 99.0 | 99.0 | 99.0 | not run | rocm | 0.50 | 2.0 GB | MIT | no |",
    ]
    assert "a \\| b" in text and "old" not in text and "keep results" in text


def test_report_is_repeatable(repo):
    root, results = repo
    rp.report("v", MODELS, results, root)
    once = (root / "README.md").read_text(encoding="utf-8")
    rp.report("v", MODELS, results, root)
    assert (root / "README.md").read_text(encoding="utf-8") == once


def test_mixed_versions_are_refused(repo):
    root, results = repo
    _write(results / "v" / "a", "run", {"status": "ok"}, version="other")
    with pytest.raises(rp.ReportError, match="other"):
        rp.report("v", MODELS, results, root)
    assert (root / "README.md").read_text(encoding="utf-8") == README


def test_failed_low_anchor_is_stated(repo):
    root, results = repo
    checks = {"dimensions": {"accent": {"repeat_mean_abs_diff": 0, "repeat_pairs": 3, "hidden_reference": _st(5),
                                        "low_anchor": {"mean": 5, "sd": None, "n": 1}}}}
    _write(results / "v", "rater_checks", checks)
    rp.report("v", MODELS, results, root)
    assert "low-anchor check failed" in (root / "docs" / "RESULTS.md").read_text(encoding="utf-8")


def test_missing_marker_is_an_error():
    with pytest.raises(rp.ReportError):
        rp.replace_block("no markers", "results", "x")
