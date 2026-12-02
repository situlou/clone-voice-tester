import json

import pytest

from cvt import scoring
from cvt.config import DataPaths
from cvt.models import MODELS_DIR, ModelError, load_model


def _stats(mean=50.0):
    return {"mean": mean, "sd": 1.0, "n": 6}


def _scores(**extra):
    s = {
        "schema_version": 1, "benchmark_version": "es-DO_v1", "id": "voxcpm2", "gate": "run", "clips": 6,
        "kpi": {"timbre": _stats(80), "words": _stats(90), "accent": None, "natural": None},
        "timbre": {"similarity": {"ecapa": _stats(0.6)}, "anchors": {"ecapa": {"ceiling": 0.8, "floor": 0.2}}},
        "words": {"wer": _stats(0.1), "cer": _stats(0.05), "wer_real": _stats(0.08), "cer_real": _stats(0.04)},
        "accent_markers": {"status": "ok", "author_features": 55, "author_markers": 132, "features": _stats(10),
                           "match": _stats(78), "clip_features_rate": 0.02, "reason": None},
        "naturalness_utmos": {"model": _stats(3.9), "real": _stats(4.1), "ratio": 0.95},
        "versions": {"normalize": "norm-1"},
    }
    s.update(extra)
    return s


def test_publish_writes_clean_scores(tmp_path):
    out = scoring.publish(_scores(), results_dir=tmp_path)
    assert json.loads(out.read_text(encoding="utf-8"))["kpi"]["timbre"]["mean"] == 80


def test_publish_refuses_transcripts(tmp_path):
    with pytest.raises((scoring.ScoreError, ModelError)):
        scoring.publish(_scores(transcript="hola"), results_dir=tmp_path)


def test_publish_refuses_bad_schema(tmp_path):
    bad = _scores()
    bad["kpi"]["accent"] = 70  # accent only comes from blind rating
    with pytest.raises(ModelError):
        scoring.publish(bad, results_dir=tmp_path)


def test_clips_dir_needs_a_finished_gate(tmp_path):
    paths = DataPaths(tmp_path / "data")
    model = load_model(MODELS_DIR / "voxcpm2")
    with pytest.raises(scoring.ScoreError, match="no run result"):
        scoring.clips_dir(paths, model, "es-DO_v1", "run", results_dir=tmp_path / "results")
    rec = tmp_path / "results" / "es-DO_v1" / "voxcpm2" / "smoke.json"
    rec.parent.mkdir(parents=True)
    rec.write_text(json.dumps({"status": "failed", "reason": "OOM", "backend_requested": "rocm"}), encoding="utf-8")
    with pytest.raises(scoring.ScoreError, match="did not finish"):
        scoring.clips_dir(paths, model, "es-DO_v1", "smoke", results_dir=tmp_path / "results")
    rec.write_text(json.dumps({"status": "ok", "reason": None, "backend_requested": "rocm"}), encoding="utf-8")
    clips = paths.artifacts / "es-DO_v1" / "voxcpm2" / "smoke-rocm"
    clips.mkdir(parents=True)
    assert scoring.clips_dir(paths, model, "es-DO_v1", "smoke", results_dir=tmp_path / "results") == clips


def test_job_lists_sentences_with_markers(tmp_path):
    job = scoring.build_job(DataPaths(tmp_path), [])
    s01 = next(s for s in job["sentences"] if s["id"] == "S01")
    assert "s_final" in s01["markers"]
    assert job["benchmark"]["scoring"]["words"]["max_worse"] == 0.5
