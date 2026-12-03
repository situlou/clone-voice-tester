import json
import re

import numpy as np
import pytest

from cvt import recording as rec


def _sine(seconds=1.0, amp=0.5):
    t = np.arange(int(seconds * rec.SAMPLE_RATE)) / rec.SAMPLE_RATE
    return (amp * np.sin(2 * np.pi * 220 * t)).astype(np.float32)


def test_analyze_levels():
    s = rec.analyze(_sine(2.0, 0.5))
    assert s["seconds"] == 2.0
    assert s["peak_dbfs"] == pytest.approx(-6.0, abs=0.1)
    assert s["rms_dbfs"] == pytest.approx(-9.0, abs=0.1)
    assert s["clipped_samples"] == 0


def test_analyze_empty():
    assert rec.analyze(np.zeros(0))["seconds"] == 0.0


def test_level_warnings():
    assert any("clipping" in w for w in rec.level_warnings(rec.analyze(_sine(1, 1.0))))
    assert any("too quiet" in w for w in rec.level_warnings(rec.analyze(_sine(1, 0.01))))
    assert any("target" in w for w in rec.level_warnings(rec.analyze(_sine(2, 0.5)), 10))
    assert rec.level_warnings(rec.analyze(_sine(9, 0.4)), 10) == []


def test_room_tone_warning():
    assert rec.room_tone_warnings(rec.analyze(_sine(1, 0.05)))
    assert not rec.room_tone_warnings(rec.analyze(_sine(1, 0.0005)))


def test_prompt_files_have_expected_counts():
    assert len(rec.load_prompts("A")) == 4
    assert len(rec.load_prompts("B")) == 10
    assert len(rec.load_prompts("C")) == 28
    assert len(rec.load_prompts("D")) == 3
    assert len(rec.load_prompts("E")) == 600


def test_reference_clips_target_6_10_20_60():
    assert [p.target_seconds for p in rec.load_prompts("A")] == [6, 10, 20, 60]


def _words(text):
    return {w.lower() for w in re.findall(r"\w+", text)}


def test_sentence_markers_appear_in_their_sentence():
    import csv

    with open(rec.PROMPT_FILES["C"], encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    types = {"s_final", "rl", "d_inter", "z_c", "n_final"}
    for r in rows:
        for m in filter(None, r["markers"].split(";")):
            word, kind = m.split(":")
            assert word.lower() in _words(r["text"]), (r["id"], word)
            assert kind in types, (r["id"], kind)


def test_no_sentence_shared_between_sets():
    texts = {}
    for s in rec.SETS:
        for p in rec.load_prompts(s):
            assert p.text not in texts, f"{s}/{p.id} repeats {texts.get(p.text)}"
            texts[p.text] = f"{s}/{p.id}"


def _write_wav(path, audio):
    import soundfile as sf

    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(path, audio, rec.SAMPLE_RATE, subtype=rec.SUBTYPE)


def test_store_saves_take_and_resumes(tmp_path):
    store = rec.SetStore(tmp_path, "B")
    p = rec.Prompt("B01", "hola")
    wav = store.wav_path("B01")
    _write_wav(wav, _sine(1))
    store.add_take(p, wav, rec.analyze(_sine(1)))
    again = rec.SetStore(tmp_path, "B")
    assert again.done_ids() == {"B01"}
    saved = json.loads((tmp_path / "B" / "manifest.json").read_text(encoding="utf-8"))
    assert saved["takes"]["B01"]["sha256"]


def test_same_audio_in_two_sets_is_refused(tmp_path):
    audio = _sine(1)
    a = rec.SetStore(tmp_path, "A")
    _write_wav(a.wav_path("A1"), audio)
    a.add_take(rec.Prompt("A1", "x"), a.wav_path("A1"), rec.analyze(audio))
    b = rec.SetStore(tmp_path, "B")
    _write_wav(b.wav_path("B01"), audio)
    with pytest.raises(rec.DuplicateAcrossSets):
        b.add_take(rec.Prompt("B01", "y"), b.wav_path("B01"), rec.analyze(audio))
    assert rec.check_no_overlap(tmp_path) == []


def test_unknown_set_refused(tmp_path):
    with pytest.raises(ValueError):
        rec.SetStore(tmp_path, "Z")


def test_pick_wasapi_twin_of_default_mic():
    from cvt.record import pick_wasapi_twin

    apis = [{"name": "MME"}, {"name": "Windows WASAPI"}]
    devices = [
        {"name": "Micrófono (4- fifine Microphone", "hostapi": 0, "max_input_channels": 1},
        {"name": "Micrófono (3- USB Audio Device)", "hostapi": 1, "max_input_channels": 1},
        {"name": "Micrófono (4- fifine Microphone)", "hostapi": 1, "max_input_channels": 1},
        {"name": "Altavoces", "hostapi": 1, "max_input_channels": 0},
    ]
    assert pick_wasapi_twin(devices, apis, 0) == 2
    assert pick_wasapi_twin(devices, apis, -1) is None
