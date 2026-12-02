"""Runner and timers, end to end with models/_dummy run by this Python (no uv env, no GPU)."""

import json
import sys

import psutil
import pytest

from cvt import runner
from cvt.config import DataPaths
from cvt.models import MODELS_DIR, Model, load_model

FAST = runner.Limits(load_s=20, sentence_s=20, generation_s=20, setup_s=20)


def _manifest(path, takes):
    path.mkdir(parents=True, exist_ok=True)
    (path / "manifest.json").write_text(json.dumps({
        "set": path.name, "sample_rate": 48000, "subtype": "PCM_24", "room_tone": None, "device": None,
        "takes": {k: {"text": t, "file": f"{k}.wav", "sha256": k, "seconds": s} for k, (t, s) in takes.items()},
    }), encoding="utf-8")


@pytest.fixture
def paths(tmp_path):
    p = DataPaths(tmp_path / "data")
    _manifest(p.recordings / "A", {"A1": ("uno", 7.0), "A2": ("dos", 12.2), "A3": ("tres", 21.9),
                                   "A4": ("cuatro", 84.5)})
    _manifest(p.recordings / "C", {"S01": ("x", 3.0), "S02": ("y", 3.0)})
    return p


def _dummy(**settings) -> Model:
    m = load_model(MODELS_DIR / "_dummy")
    spec = {**m.spec, "settings": {**m.spec["settings"], **settings}}
    if "backends" in settings:
        spec["backends"] = spec["settings"].pop("backends")
    return Model(m.id, m.folder, spec)


def _smoke(paths, tmp_path, model, limits=FAST):
    return runner.smoke(model, paths, limits=limits, results_dir=tmp_path / "results", python=sys.executable)


def test_adapter_cleanup_runs_before_fast_exit(paths, tmp_path):
    # Adapters stop helper processes (fish-speech's server) with atexit; os._exit must not skip it.
    marker = tmp_path / "cleaned.txt"
    run = _smoke(paths, tmp_path, _dummy(atexit_file=str(marker)))
    assert run["status"] == "ok", run
    assert marker.read_text(encoding="utf-8") == "cleaned"


def test_normal_smoke_is_ok(paths, tmp_path):
    run = _smoke(paths, tmp_path, _dummy())
    assert run["status"] == "ok", run
    assert run["clips"] == 6               # 3 sentences x 2 passes (warm-up + measured)
    assert run["device_actual"] == "cpu"
    assert run["reference_seconds"] == 21.9          # longest A take within the 20 s limit (+15%)
    saved = tmp_path / "results" / run["benchmark_version"] / "_dummy" / "smoke.json"
    assert json.loads(saved.read_text(encoding="utf-8"))["status"] == "ok"


def test_reference_respects_model_limit(paths):
    assert runner.choose_reference(paths.recordings, 10)["id"] == "A1"
    assert runner.choose_reference(paths.recordings, 30)["id"] == "A3"   # A4 is kept for Phase 1.5


def test_generation_over_limit_is_killed(paths, tmp_path):
    limits = runner.Limits(load_s=20, sentence_s=20, generation_s=1.0, setup_s=20)
    before = {p.pid for p in psutil.process_iter()}
    run = _smoke(paths, tmp_path, _dummy(gen_delay_s=3), limits)
    assert run["reason"] == "TIMEBOX_EXCEEDED"
    leftover = [p for p in psutil.process_iter(["cmdline"])
                if p.pid not in before and "adapter.py" in " ".join(p.info["cmdline"] or [])]
    assert leftover == []


def test_long_load_does_not_count_against_generation(paths, tmp_path):
    limits = runner.Limits(load_s=20, sentence_s=20, generation_s=2.0, setup_s=20)
    run = _smoke(paths, tmp_path, _dummy(load_delay_s=3), limits)
    assert run["status"] == "ok", run
    assert run["load_seconds"] >= 3


def test_load_over_limit(paths, tmp_path):
    limits = runner.Limits(load_s=1.0, sentence_s=20, generation_s=20, setup_s=20)
    run = _smoke(paths, tmp_path, _dummy(load_delay_s=5), limits)
    assert run["reason"] == "TIMEBOX_EXCEEDED:load"


def test_projected_over_limit_fails_the_gate(paths, tmp_path):
    _manifest(paths.recordings / "C", {"S01": ("x", 50_000.0)})
    run = _smoke(paths, tmp_path, _dummy(gen_delay_s=0.2))
    assert run["reason"] == "TIMEBOX_EXCEEDED:projected"
    assert run["projected_full_run_minutes"] > 20


def test_oom_moves_to_next_backend(paths, tmp_path):
    run = _smoke(paths, tmp_path, _dummy(fail_on="S06", fail_with="oom", backends=["rocm", "cpu"]))
    assert run["reason"] == "OOM"
    assert [a["backend"] for a in run["attempts"]] == ["rocm", "cpu"]


def test_model_error_does_not_fall_back(paths, tmp_path):
    run = _smoke(paths, tmp_path, _dummy(fail_on="S06", fail_with="error", backends=["rocm", "cpu"]))
    assert run["reason"] == "MODEL_ERROR"
    assert [a["backend"] for a in run["attempts"]] == ["rocm"]
    assert run["clips"] == 1


def test_rtf_median_resists_one_slow_clip():
    # Smoke run (3 clips): one kernel-compile outlier, wherever it is, does not decide the median.
    clips = [{"seconds_compute": 1, "seconds_audio": 2}, {"seconds_compute": 40, "seconds_audio": 5},
             {"seconds_compute": 1, "seconds_audio": 2}]
    assert runner.rtf_median(clips) == 0.5


def test_rtf_ignores_first_seed_pass():
    cold = [{"seed": 0, "seconds_compute": 30, "seconds_audio": 1}] * 3
    warm = [{"seed": 1, "seconds_compute": 1, "seconds_audio": 1}] * 3
    assert runner.rtf_median(cold + warm) == 1.0


def test_rtf_skips_warmup_on_longer_runs():
    slow = {"seconds_compute": 10, "seconds_audio": 1}
    fast = {"seconds_compute": 1, "seconds_audio": 2}
    assert runner.rtf_median([slow, fast, fast, fast]) == 0.5


def test_rocm_backend_env_is_passed(paths):
    from cvt import envs

    bench = {"backend_env": {"rocm": {"TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL": "1"}}}
    assert envs.adapter_env(paths, True, "rocm", bench)["TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL"] == "1"
    assert "TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL" not in envs.adapter_env(paths, True, "cpu", bench)


def test_run_json_has_no_private_keys(paths, tmp_path):
    from cvt.privacy import FORBIDDEN_RESULT_KEYS

    run = _smoke(paths, tmp_path, _dummy())
    assert not FORBIDDEN_RESULT_KEYS & set(run)


# ---- Gate 2 (cvt run)

def _run(paths, tmp_path, model, limits=FAST, **kw):
    return runner.full_run(model, paths, limits=limits, results_dir=tmp_path / "results",
                           python=sys.executable, **kw)


def test_full_run_makes_every_clip_and_drops_stale_ones(paths, tmp_path):
    smoke = _smoke(paths, tmp_path, _dummy())
    out = paths.artifacts / smoke["benchmark_version"] / "_dummy" / f"run-{smoke['backend_requested']}"
    out.mkdir(parents=True)
    (out / "S99_s9.wav").write_bytes(b"old")
    run = _run(paths, tmp_path, _dummy())
    assert run["status"] == "ok", run
    assert run["gate"] == "run"
    assert run["clips"] == len(runner.sentences()) * 3
    assert len(list(out.glob("S*_s*.wav"))) == run["clips"]
    assert not (out / "S99_s9.wav").exists()
    results = tmp_path / "results" / run["benchmark_version"] / "_dummy"
    assert json.loads((results / "run.json").read_text(encoding="utf-8"))["status"] == "ok"
    assert json.loads((results / "smoke.json").read_text(encoding="utf-8"))["gate"] == "smoke"
    with pytest.raises(runner.RunError, match="already"):
        _run(paths, tmp_path, _dummy())


def test_full_run_needs_gate_1(paths, tmp_path):
    with pytest.raises(runner.RunError, match="no smoke"):
        _run(paths, tmp_path, _dummy())


def test_projected_over_limit_blocks_full_run(paths, tmp_path):
    _manifest(paths.recordings / "C", {"S01": ("x", 50_000.0)})
    _smoke(paths, tmp_path, _dummy(gen_delay_s=0.2))
    with pytest.raises(runner.RunError, match="projected"):
        _run(paths, tmp_path, _dummy())


def test_full_run_over_limit_is_stopped(paths, tmp_path):
    _smoke(paths, tmp_path, _dummy())
    limits = runner.Limits(load_s=20, sentence_s=20, generation_s=1.0, setup_s=20)
    run = _run(paths, tmp_path, _dummy(gen_delay_s=3), limits)
    assert run["status"] == "failed"
    assert run["reason"] == "TIMEBOX_EXCEEDED"


def test_lock_hash_ignores_line_endings(tmp_path, monkeypatch):
    from cvt import envs

    monkeypatch.setattr(envs, "backend_dir", lambda model, backend: tmp_path)
    (tmp_path / "uv.lock").write_bytes(b"a\nb\n")
    lf = envs.lock_hash(None, "cpu")
    (tmp_path / "uv.lock").write_bytes(b"a\r\nb\r\n")
    assert envs.lock_hash(None, "cpu") == lf
