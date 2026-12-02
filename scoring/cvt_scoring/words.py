"""Intelligibility (design item 36): Whisper large-v3 (faster-whisper, int8, CPU) transcribes the clip
and its real twin; WER/CER after the same Spanish normalization."""

from __future__ import annotations

from pathlib import Path

import jiwer
import numpy as np

from cvt_scoring import text_norm


class Transcriber:
    def __init__(self, cfg: dict, cache: Path):
        from faster_whisper import WhisperModel
        from huggingface_hub import snapshot_download

        w = cfg["whisper"]
        local = snapshot_download(w["hf_id"], revision=w["revision"], cache_dir=str(cache / "hf" / "hub"))
        self.model = WhisperModel(local, device="cpu", compute_type=cfg.get("compute_type", "int8"))
        self.beam = int(cfg.get("beam_size", 5))

    def __call__(self, audio16: np.ndarray) -> str:
        segments, _ = self.model.transcribe(np.asarray(audio16, dtype=np.float32), language="es", temperature=0.0,
                                            beam_size=self.beam, condition_on_previous_text=False, vad_filter=False)
        return " ".join(s.text.strip() for s in segments).strip()


def error_rates(reference: str, hypothesis: str) -> dict[str, float]:
    ref = text_norm.tolerant(reference)
    hyp = text_norm.tolerant(hypothesis)
    if not hyp:
        return {"wer": 1.0, "cer": 1.0}
    return {"wer": float(jiwer.wer(ref, hyp)), "cer": float(jiwer.cer(ref, hyp))}
