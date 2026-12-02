"""Blind rating: session building, the local server, and reveal."""

import json
import threading
import urllib.error
import urllib.request

import numpy as np
import pytest
import soundfile as sf

from cvt import reveal as rv
from cvt.config import DataPaths
from cvt.rate import server
from cvt.rate import session as ses

BENCH = {"benchmark_version": "v", "seeds": {"rating": [0]}, "rating_sentences": [f"S0{i}" for i in range(1, 9)]}


@pytest.fixture
def env(tmp_path):
    paths, results = DataPaths(tmp_path / "data"), tmp_path / "results"
    tone = 0.1 * np.sin(np.arange(4800) * 0.8)
    for m in ("m1", "m2"):
        (results / "v" / m).mkdir(parents=True)
        (results / "v" / m / "run.json").write_text('{"status": "ok"}', encoding="utf-8")
    for s in BENCH["rating_sentences"]:
        files = [ses.source(paths, "v", {"id": m, "sentence": s}, 0) for m in ("m1", "m2", "_real")]
        for f in files:
            f.parent.mkdir(parents=True, exist_ok=True)
            sf.write(str(f), tone, 48000)
    return paths, results


def _rate_all(paths, session, score_of):
    info = ses.load_key(paths)["sessions"][session]
    for it in info["items"]:
        v = score_of(it)
        ses.record(paths, session, info["dimension"], it["clip"], v, v is None)


def test_session_contents(env):
    paths, results = env
    s = ses.create(paths, "accent", BENCH, results, seed=1)
    items = ses.load_key(paths)["sessions"][s]["items"]
    kinds = [i["kind"] for i in items]
    assert (kinds.count("model"), kinds.count("reference"), kinds.count("anchor")) == (16, 8, 1)
    assert kinds.count("repeat") == 2
    assert len({i["clip"] for i in items}) == len(items)
    assert len(list((paths.ratings / "clips" / s).glob("*.wav"))) == len(items)


def test_every_repeat_comes_after_its_original():
    for seed in range(50):
        items = ses.plan(["a", "b", "c"], BENCH["rating_sentences"], seed)
        for n, it in enumerate(items):
            if it["kind"] == "repeat":
                first = next(i for i, o in enumerate(items)
                             if o["kind"] == "model" and (o["id"], o["sentence"]) == (it["id"], it["sentence"]))
                assert n - first > 1


def test_low_pass_removes_high_sounds():
    t = np.arange(48000) / 48000
    low, high = np.sin(2 * np.pi * 1000 * t), np.sin(2 * np.pi * 8000 * t)
    assert np.allclose(ses.low_pass(low + high, 48000), low, atol=1e-6)


def test_unfinished_session_resumes_and_stays_blind(env):
    paths, results = env
    s, resumed = ses.open_session(paths, "accent", BENCH, results)
    assert not resumed
    assert ses.open_session(paths, "accent", BENCH, results) == (s, True)
    with pytest.raises(ses.RateError):
        rv.reveal(paths, "v", results)


def test_missing_clips_are_reported(env):
    paths, results = env
    ses.source(paths, "v", {"id": "m2", "sentence": "S01"}, 0).unlink()
    with pytest.raises(ses.RateError, match="m2"):
        ses.create(paths, "accent", BENCH, results)


def test_reveal_averages_and_checks(env):
    paths, results = env
    s = ses.create(paths, "accent", BENCH, results, seed=1)

    def score(it):
        if it["kind"] == "repeat":
            return 5
        if it["kind"] == "model" and it["id"] == "m2" and it["sentence"] == "S01":
            return None
        return {"m1": 4, "m2": 2, "_real": 5, "_anchor": 1}[it["id"]]

    _rate_all(paths, s, score)
    rv.reveal(paths, "v", results)
    m1 = json.loads((results / "v" / "m1" / "ratings.json").read_text(encoding="utf-8"))["dimensions"]["accent"]
    m2 = json.loads((results / "v" / "m2" / "ratings.json").read_text(encoding="utf-8"))["dimensions"]["accent"]
    assert (m1["mean"], m1["n"], m1["score"]) == (4, 8, 75.0)   # repeats are not in the average
    assert (m2["mean"], m2["n"], m2["broken_rate"]) == (2, 7, 0.125)
    checks = json.loads((results / "v" / "rater_checks.json").read_text(encoding="utf-8"))["dimensions"]["accent"]
    assert checks["hidden_reference"]["mean"] == 5
    assert checks["low_anchor"]["mean"] == 1
    assert checks["repeat_mean_abs_diff"] >= 1


def test_server_saves_once_and_leaks_nothing(env):
    paths, results = env
    s = ses.create(paths, "natural", BENCH, results)
    srv = server.make_server(paths, s)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{srv.server_address[1]}"

    def post(data, **headers):
        req = urllib.request.Request(base + "/rate", json.dumps(data).encode(),
                                     {"Content-Type": "application/json", **headers})
        return json.load(urllib.request.urlopen(req))

    try:
        raw = urllib.request.urlopen(base + "/state").read().decode()
        assert "m1" not in raw and "m2" not in raw and "_real" not in raw
        clip = json.loads(raw)["next"]
        assert urllib.request.urlopen(f"{base}/clip/{clip}").read(4) == b"RIFF"
        assert b"rate.js" in urllib.request.urlopen(base + "/").read()
        assert post({"clip": clip, "score": 3})["done"] == 1
        assert post({"clip": clip, "score": 5})["done"] == 1
        assert [r["score"] for r in ses.rows(paths, s)] == ["3"]
        for bad in ({"clip": clip, "score": 9}, {"clip": "nope", "score": 3}, {}, []):
            with pytest.raises(urllib.error.HTTPError):
                post(bad)
        with pytest.raises(urllib.error.HTTPError):
            post({"clip": clip, "score": 3}, Host="evil.example")
        with pytest.raises(urllib.error.HTTPError):
            urllib.request.urlopen(base + "/clip/../key.json")
    finally:
        srv.shutdown()
        srv.server_close()
