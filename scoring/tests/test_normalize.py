import numpy as np
import pyloudnorm
import pytest
from cvt_scoring import normalize


def _tone(sr=48000, seconds=3.0, amp=0.05, silence=1.0):
    t = np.arange(int(sr * seconds)) / sr
    tone = amp * np.sin(2 * np.pi * 220 * t)
    pad = np.zeros(int(sr * silence))
    return np.concatenate([pad, tone, pad]), sr


def test_tone_reaches_target_loudness():
    audio, sr = _tone()
    out = normalize.normalize(audio, sr)
    for rate, signal in out.items():
        assert pyloudnorm.Meter(rate).integrated_loudness(signal.astype(np.float64)) == pytest.approx(-23, abs=0.5)


def test_silence_is_trimmed_with_padding():
    audio, sr = _tone(seconds=2.0, silence=1.0)
    out = normalize.normalize(audio, sr)[normalize.SCORE_SR]
    assert len(out) / normalize.SCORE_SR == pytest.approx(2.2, abs=0.03)  # 2 s + 100 ms each side


def test_stereo_becomes_mono_and_rates():
    audio, sr = _tone()
    out = normalize.normalize(np.stack([audio, audio], axis=1), sr)
    assert set(out) == {16000, 48000}
    assert out[16000].ndim == 1
