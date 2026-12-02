"""Audio normalization (design item 33): one versioned step for every clip, real ones included.

mono -> trim leading/trailing silence -> loudness -23 LUFS -> soxr resample to 16 kHz (scorers)
and 48 kHz (listening). Only these copies are scored and played.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pyloudnorm
import soundfile as sf
import soxr

VERSION = "norm-1"
SCORE_SR = 16000
LISTEN_SR = 48000


@dataclass(frozen=True)
class Settings:
    lufs: float = -23.0
    trim_db: float = -40.0
    trim_pad_ms: float = 100.0


def to_mono(audio: np.ndarray) -> np.ndarray:
    audio = np.asarray(audio, dtype=np.float64)
    return audio.mean(axis=1) if audio.ndim == 2 else audio


def trim(audio: np.ndarray, sr: int, threshold_db: float, pad_ms: float, frame_ms: float = 10.0) -> np.ndarray:
    """Cut leading and trailing frames whose RMS is below threshold_db (relative to full scale)."""
    frame = max(1, int(sr * frame_ms / 1000))
    n = len(audio) // frame
    if n == 0:
        return audio
    rms = np.sqrt(np.mean(audio[: n * frame].reshape(n, frame) ** 2, axis=1) + 1e-20)
    loud = np.flatnonzero(20 * np.log10(rms) > threshold_db)
    if loud.size == 0:
        return audio
    pad = int(sr * pad_ms / 1000)
    start = max(0, loud[0] * frame - pad)
    end = min(len(audio), (loud[-1] + 1) * frame + pad)
    return audio[start:end]


def loudness_normalize(audio: np.ndarray, sr: int, target_lufs: float) -> np.ndarray:
    meter = pyloudnorm.Meter(sr)
    if len(audio) < int(0.4 * sr):  # the meter needs one 400 ms block
        audio_for_meter = np.pad(audio, (0, int(0.4 * sr) - len(audio)))
    else:
        audio_for_meter = audio
    loudness = meter.integrated_loudness(audio_for_meter)
    if not np.isfinite(loudness):
        return audio
    out = audio * (10 ** ((target_lufs - loudness) / 20))
    peak = np.max(np.abs(out)) if len(out) else 0.0
    return out / peak * 0.99 if peak > 0.99 else out  # never clip; rare at -23 LUFS


def normalize(audio: np.ndarray, sr: int, settings: Settings = Settings()) -> dict[int, np.ndarray]:
    mono = to_mono(audio)
    mono = trim(mono, sr, settings.trim_db, settings.trim_pad_ms)
    mono = loudness_normalize(mono, sr, settings.lufs)
    return {rate: (mono if rate == sr else soxr.resample(mono, sr, rate, quality="VHQ")).astype(np.float32)
            for rate in (SCORE_SR, LISTEN_SR)}


def normalize_file(src: Path, out16: Path, out48: Path, settings: Settings = Settings()) -> np.ndarray:
    """Writes both copies (float WAV) and returns the 16 kHz signal."""
    audio, sr = sf.read(str(src), always_2d=False)
    copies = normalize(audio, sr, settings)
    for path, rate in ((out16, SCORE_SR), (out48, LISTEN_SR)):
        path.parent.mkdir(parents=True, exist_ok=True)
        sf.write(str(path), copies[rate], rate, subtype="FLOAT")
    return copies[SCORE_SR]
