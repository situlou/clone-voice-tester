"""Automatic naturalness (design item 38): UTMOS22 (SpeechMOS), reported beside the author's own
recordings. Not part of Overall; the blind rating is the main naturalness score."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from cvt_scoring.normalize import SCORE_SR


class Utmos:
    def __init__(self, cfg: dict, cache: Path):
        torch.hub.set_dir(str(cache / "torch_hub"))
        repo, entry = cfg["repo"], cfg["entry"]
        try:
            self.model = torch.hub.load(repo, entry, trust_repo=True, skip_validation=True)
        except Exception:  # noqa: BLE001 - offline after the first download: use the cached checkout
            owner, rest = repo.split("/", 1)
            name, tag = rest.split(":")
            local = cache / "torch_hub" / f"{owner}_{name}_{tag}"
            self.model = torch.hub.load(str(local), entry, source="local", trust_repo=True)
        self.model.eval()

    @torch.inference_mode()
    def __call__(self, audio16: np.ndarray) -> float:
        return float(self.model(torch.from_numpy(np.asarray(audio16, dtype=np.float32))[None], SCORE_SR).item())
