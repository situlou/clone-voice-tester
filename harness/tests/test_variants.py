"""Phase 1.5: pick rule, variant inputs, same-session ratings and the README flag."""

import json
import shutil
import sys
from types import SimpleNamespace

import pytest
from test_report import README, _model, _st, _write
from test_reveal import BENCH, _rate_all, env  # noqa: F401
from test_runner_timeouts import FAST, _dummy, _manifest, paths  # noqa: F401

from cvt import report as rp
from cvt import reveal as rv
from cvt import runner, scoring, variants
from cvt.models import Model
from cvt.rate import session as ses

CFG = variants.load_config()
V = "es-DO_v1"


def _respelled_cfg(checked):
    spec = {**CFG["variants"]["text-respelled"], "author_checked": checked}
    return {**CFG, "variants": {"text-respelled": spec}}


def test_pick_is_top_three_plus_voxcpm2_once(tmp_path):
    for mid, accent in (("a", 50), ("b", 60), ("c", 70), ("voxcpm2", 10)):
        _model(tmp_path, mid, 80, 80, accent, 80)
    assert variants.pick("v", CFG, tmp_path) == ["c", "b", "a", "voxcpm2"]
    _model(tmp_path, "voxcpm2", 80, 80, 90, 80)
    assert variants.pick("v", CFG, tmp_path) == ["voxcpm2", "c", "b"]
    assert variants.load_picks("v", tmp_path) == ["voxcpm2", "c", "b"]


def test_ref_long_uses_a4_or_is_not_applicable(paths, tmp_path):  # noqa: F811
    m = _dummy()

    def limited(seconds):
        return Model(m.id, m.folder, {**m.spec, "cloning": {**m.spec["cloning"], "max_ref_seconds": seconds}})

    assert variants.build(limited(None), "ref-long", CFG, paths).reference["id"] == "A4"
    short = limited(20)
    r = variants.run(short, "ref-long", paths, results_dir=tmp_path, cfg=CFG)
    assert isinstance(r, variants.NotApplicable)
    status = json.loads((tmp_path / V / "_dummy@ref-long" / "status.json").read_text(encoding="utf-8"))
    assert status["reason"] == "VARIANT_NOT_APPLICABLE"
    chatterbox = Model("chatterbox", m.folder, limited(None).spec)
    assert isinstance(variants.build(chatterbox, "ref-long", CFG, paths), variants.NotApplicable)


def test_ref_spont_needs_the_checked_transcript(paths):  # noqa: F811
    _manifest(paths.recordings / "D", {"D1": ("the question", 54.5)})
    with pytest.raises(runner.RunError, match="transcript"):
        variants.build(_dummy(), "ref-spont", CFG, paths)
    (paths.recordings / "D" / "D1.txt").write_text("what was said\n", encoding="utf-8")
    assert variants.build(_dummy(), "ref-spont", CFG, paths).reference["transcript"] == "what was said"


def test_respelled_is_refused_until_checked(paths):  # noqa: F811
    with pytest.raises(runner.RunError, match="check"):
        variants.build(_dummy(), "text-respelled", _respelled_cfg(False), paths)


def test_respelled_job_and_standard_scoring(paths, tmp_path):  # noqa: F811
    cfg, results = _respelled_cfg(True), tmp_path / "results"
    runner.smoke(_dummy(), paths, limits=FAST, results_dir=results, python=sys.executable)
    r = variants.run(_dummy(), "text-respelled", paths, results, limits=FAST, python=sys.executable, cfg=cfg)
    assert (r["id"], r["status"], r["clips"]) == ("_dummy@text-respelled", "ok", 84)
    out = paths.artifacts / V / "_dummy@text-respelled" / f"run-{r['backend_requested']}"
    job = json.loads((out / "job.json").read_text(encoding="utf-8"))
    generated = {s["id"]: s["text"] for s in job["sentences"]}
    scored = {s["id"]: s["text"] for s in scoring.build_job(paths, [])["sentences"]}
    assert generated.keys() == scored.keys()
    assert generated["S22"] != scored["S22"]
    assert not (results / V / "_dummy" / "run.json").exists()  # the base result is untouched
    with pytest.raises(runner.RunError, match="--force"):
        variants.run(_dummy(), "text-respelled", paths, results, limits=FAST, python=sys.executable, cfg=cfg)
    as_v = variants.as_variant(_dummy(), "text-respelled")
    assert scoring.clips_dir(paths, as_v, V, "run", results) == out


@pytest.mark.parametrize(("accent", "words", "timbre", "expected"), [
    (25, -10, -10, True), (24, 0, 0, False), (40, -10.1, 0, False), (40, 0, -10.1, False), (None, 0, 0, False),
])
def test_flag(accent, words, timbre, expected):
    assert rp.improved({"accent": accent, "words": words, "timbre": timbre}, CFG["flag"]) is expected


def test_variant_sessions_never_change_phase_one(env):  # noqa: F811
    p, results = env
    s = ses.create(p, "accent", BENCH, results, seed=1)
    _rate_all(p, s, lambda it: 4)
    rv.reveal(p, "v", results)
    frozen = [results / "v" / "m1" / "ratings.json", results / "v" / "rater_checks.json"]
    before = [f.read_text(encoding="utf-8") for f in frozen]
    (results / "v" / "m1@ref-long").mkdir()
    (results / "v" / "m1@ref-long" / "run.json").write_text('{"status": "ok"}', encoding="utf-8")
    shutil.copytree(p.artifacts / "v" / "m1", p.artifacts / "v" / "m1@ref-long")
    s2, resumed = ses.open_session(p, "accent", BENCH, results, phase="variants")
    assert not resumed
    assert ses.load_key(p)["sessions"][s2]["models"] == ["m1", "m1@ref-long"]  # m2 has no variant
    assert ses.run_models("v", results) == ["m1", "m2"]
    _rate_all(p, s2, lambda it: 3 if it["id"] == "m1@ref-long" else 2)
    rv.reveal(p, "v", results)
    assert [f.read_text(encoding="utf-8") for f in frozen] == before
    r = json.loads((results / "v" / "m1@ref-long" / "ratings.json").read_text(encoding="utf-8"))
    assert (r["dimensions"]["accent"]["mean"], r["base_dimensions"]["accent"]["mean"]) == (3, 2)


def test_report_puts_the_variant_under_its_base(tmp_path):
    (tmp_path / "README.md").write_text(README, encoding="utf-8")
    results = tmp_path / "results"
    _model(results, "a", 80, 80, 40, 80)
    _model(results, "b", 70, 70, 30, 70)
    _model(results, "a@ref-long", 78, 81, 60, 75)
    f = results / "v" / "a@ref-long" / "ratings.json"
    data = json.loads(f.read_text(encoding="utf-8"))
    data["base_dimensions"] = {d: {**_st(3), "score": s, "broken_rate": 0.0}
                               for d, s in (("accent", 35), ("natural", 80))}
    _write(f.parent, "ratings", data)
    models = [SimpleNamespace(id=i, name=i.upper(), spec={"licence": "MIT"}) for i in "ab"]
    rp.report("v", models, results, tmp_path)
    text = (tmp_path / "README.md").read_text(encoding="utf-8")
    rows = [line for line in text.splitlines() if "| rocm |" in line]
    assert [r.split("|")[1].strip() for r in rows] == ["1", "↳", "2"]
    assert "60.0 (+25.0)" in rows[1] and "78.0 (-2.0)" in rows[1]
    assert "accent improved without fine-tuning" in text
