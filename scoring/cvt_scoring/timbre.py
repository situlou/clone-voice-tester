"""Speaker similarity (design item 34): ECAPA and WavLM-sv embeddings, cosine similarity, on the CPU.

Each clip's similarity is its mean cosine similarity to the set B embeddings. Per encoder:
ceiling = mean pairwise similarity within set B; floor = mean similarity of set B to the floor voices.
"""

from __future__ import annotations

from itertools import combinations
from pathlib import Path

import numpy as np
import torch

from cvt_scoring.normalize import SCORE_SR


def _unit(v: np.ndarray) -> np.ndarray:
    return v / (np.linalg.norm(v) + 1e-12)


class Ecapa:
    name = "ecapa"

    def __init__(self, cfg: dict, cache: Path):
        from speechbrain.inference.speaker import EncoderClassifier
        from speechbrain.utils.fetching import LocalStrategy

        # COPY: Windows without Developer Mode cannot create the symlinks SpeechBrain uses by default.
        self.model = EncoderClassifier.from_hparams(
            source=cfg["hf_id"], revision=cfg["revision"], savedir=str(cache / "speechbrain" / "ecapa"),
            huggingface_cache_dir=str(cache / "hf" / "hub"), run_opts={"device": "cpu"},
            local_strategy=LocalStrategy.COPY)

    @torch.inference_mode()
    def embed(self, audio16: np.ndarray) -> np.ndarray:
        emb = self.model.encode_batch(torch.from_numpy(np.asarray(audio16, dtype=np.float32))[None])
        return _unit(emb.squeeze().numpy().astype(np.float64))


class WavLM:
    name = "wavlm"

    def __init__(self, cfg: dict, cache: Path):
        from transformers import AutoFeatureExtractor, WavLMForXVector

        kw = {"revision": cfg["revision"], "cache_dir": str(cache / "hf" / "hub")}
        self.fe = AutoFeatureExtractor.from_pretrained(cfg["hf_id"], **kw)
        self.model = WavLMForXVector.from_pretrained(cfg["hf_id"], **kw).eval()

    @torch.inference_mode()
    def embed(self, audio16: np.ndarray) -> np.ndarray:
        x = self.fe(np.asarray(audio16, dtype=np.float32), sampling_rate=SCORE_SR, return_tensors="pt")
        return _unit(self.model(**x).embeddings.squeeze().numpy().astype(np.float64))


def mean_similarity(emb: np.ndarray, refs: np.ndarray) -> float:
    return float(np.mean(refs @ emb))


def ceiling(refs: np.ndarray) -> float:
    return float(np.mean([refs[i] @ refs[j] for i, j in combinations(range(len(refs)), 2)]))


def floor(refs: np.ndarray, others: np.ndarray) -> float:
    return float(np.mean(refs @ others.T))
