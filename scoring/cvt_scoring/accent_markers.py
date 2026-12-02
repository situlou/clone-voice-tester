"""Automatic accent check (design item 37). Reported, not part of Overall.

For each marker in eval/sentences/es-DO_v1.tsv ("word:kind"), the clip's pronunciation of that sound
is compared with the author's real twin of the same sentence:
  1. espeak-ng gives each word's expected (standard) phonemes.
  2. A wav2vec2 phoneme recognizer transcribes the audio (no word boundaries).
  3. An edit-distance alignment maps each expected phoneme to what was heard (or to nothing).
  4. The marked sound gets a label ("s", "h", "0" = dropped, ...) and a Caribbean flag.
Score = % of the author's Caribbean features (markers where the real twin sounds Caribbean) that the
clip also says the Caribbean way. Markers where the author speaks the standard way do not count, so
a model is not rewarded for standard pronunciation the author happens to share.
Self-check: if the recognizer finds fewer than min_self_features Caribbean features in the author's
own set C, it cannot see this accent and the check is reported as disabled.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from cvt_scoring.normalize import SCORE_SR

KINDS = ("s_final", "rl", "d_inter", "z_c", "n_final")
VOWELS = set("aeiouɛɔɐəɪʊ")
_LABELS = {
    "s_final": {"s": "s", "z": "s", "h": "h", "x": "h", "ç": "h", "ɦ": "h"},
    "rl": {"ɾ": "r", "r": "r", "ɹ": "r", "l": "l", "ɫ": "l", "i": "i", "j": "i", "ɪ": "i"},
    "d_inter": {"ð": "d", "d": "d"},
    "z_c": {"θ": "θ", "s": "s", "z": "s"},
    "n_final": {"n": "n", "ŋ": "ŋ", "m": "m"},
}


@dataclass(frozen=True)
class Marker:
    word: str
    kind: str


def parse_markers(field: str) -> list[Marker]:
    out = []
    for item in (field or "").split(";"):
        if ":" in item:
            word, kind = item.split(":", 1)
            if kind.strip() in KINDS:
                out.append(Marker(word.strip(), kind.strip()))
    return out


def words_of(text: str) -> list[str]:
    return re.findall(r"[^\W\d_]+", text.lower())


def align(expected: list[str], heard: list[str]) -> list[str | None]:
    """For each expected phoneme, the heard phoneme it aligns to, or None if it was dropped."""
    n, m = len(expected), len(heard)
    cost = np.zeros((n + 1, m + 1))
    cost[:, 0] = np.arange(n + 1)
    cost[0, :] = np.arange(m + 1)
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            sub = 0.0 if expected[i - 1] == heard[j - 1] else 1.0
            cost[i, j] = min(cost[i - 1, j - 1] + sub, cost[i - 1, j] + 1, cost[i, j - 1] + 1)
    out: list[str | None] = [None] * n
    i, j = n, m
    while i > 0 and j > 0:
        sub = 0.0 if expected[i - 1] == heard[j - 1] else 1.0
        if cost[i, j] == cost[i - 1, j - 1] + sub:
            out[i - 1] = heard[j - 1]
            i, j = i - 1, j - 1
        elif cost[i, j] == cost[i - 1, j] + 1:
            i -= 1
        else:
            j -= 1
    return out


def target_index(phones: list[str], kind: str) -> int | None:
    """Which of the word's expected phonemes the marker is about."""
    def is_cons(k):
        return 0 <= k < len(phones) and phones[k] not in VOWELS

    def syllable_final(targets: tuple[str, ...]) -> int | None:
        # The last such sound that ends a syllable: word-final ("antes") or before a consonant ("esta").
        hits = [k for k, p in enumerate(phones) if p in targets and (k == len(phones) - 1 or is_cons(k + 1))]
        return hits[-1] if hits else None

    if kind == "s_final":
        return syllable_final(("s", "z"))
    if kind == "n_final":
        return syllable_final(("n", "ŋ"))
    if kind == "z_c":
        return next((k for k, p in enumerate(phones) if p == "θ"), None)
    if kind == "d_inter":
        return next((k for k in range(1, len(phones) - 1) if phones[k] in ("ð", "d")
                     and phones[k - 1] in VOWELS and phones[k + 1] in VOWELS), None)
    if kind == "rl":
        return syllable_final(("ɾ", "r", "l"))
    return None


def label(kind: str, heard: str | None) -> str:
    return "0" if heard is None else _LABELS[kind].get(heard, "other")


def is_caribbean(kind: str, expected: str, got: str) -> bool:
    if kind == "s_final":
        return got in ("h", "0")
    if kind == "rl":
        return got in ("i", "0") or (expected in ("ɾ", "r") and got == "l") or (expected == "l" and got == "r")
    if kind == "d_inter":
        return got == "0"
    if kind == "z_c":
        return got == "s"
    if kind == "n_final":
        return got in ("ŋ", "0")
    return False


class Checker:
    def __init__(self, cfg: dict, cache: Path):
        from phonemizer.backend import EspeakBackend
        from transformers import AutoProcessor, Wav2Vec2ForCTC

        r = cfg["recognizer"]
        kw = {"revision": r["revision"], "cache_dir": str(cache / "hf" / "hub")}
        self.proc = AutoProcessor.from_pretrained(r["hf_id"], **kw)
        self.model = Wav2Vec2ForCTC.from_pretrained(r["hf_id"], **kw).eval()
        self.espeak = EspeakBackend(cfg.get("espeak_voice", "es"), preserve_punctuation=False, with_stress=False)
        self._expected: dict[str, list[list[str]]] = {}

    def expected(self, text: str) -> list[list[str]]:
        if text not in self._expected:
            from phonemizer.separator import Separator

            ws = words_of(text)
            ph = self.espeak.phonemize(ws, separator=Separator(phone=" ", word="|"), strip=True)
            self._expected[text] = [p.replace("|", " ").split() for p in ph]
        return self._expected[text]

    @torch.inference_mode()
    def heard(self, audio16: np.ndarray) -> list[str]:
        x = self.proc(np.asarray(audio16, dtype=np.float32), sampling_rate=SCORE_SR, return_tensors="pt")
        ids = self.model(**x).logits.argmax(-1)
        return self.proc.batch_decode(ids)[0].split()

    def labels(self, text: str, markers: list[Marker], audio16: np.ndarray) -> list[dict]:
        words = words_of(text)
        per_word = self.expected(text)
        flat, owner = [], []
        for w_i, phones in enumerate(per_word):
            flat += phones
            owner += [w_i] * len(phones)
        aligned = align(flat, self.heard(audio16))
        starts = [owner.index(w) if w in owner else None for w in range(len(words))]
        used: set[int] = set()
        out = []
        for mk in markers:
            # A word listed twice with the same kind refers to its next occurrence in the sentence.
            w_i = next((k for k, w in enumerate(words) if w == mk.word.lower() and (k, mk.kind) not in used), None)
            if w_i is None or starts[w_i] is None:
                out.append({"word": mk.word, "kind": mk.kind, "label": None})
                continue
            used.add((w_i, mk.kind))
            t = target_index(per_word[w_i], mk.kind)
            if t is None:
                out.append({"word": mk.word, "kind": mk.kind, "label": None})
                continue
            exp = per_word[w_i][t]
            got = label(mk.kind, aligned[starts[w_i] + t])
            out.append({"word": mk.word, "kind": mk.kind, "expected": exp, "label": got,
                        "caribbean": is_caribbean(mk.kind, exp, got)})
        return out


def feature_score(clip: list[dict], twin: list[dict]) -> float | None:
    """% of the twin's Caribbean features that the clip reproduces (None if the twin has none)."""
    pairs = [a for a, b in zip(clip, twin, strict=True) if b.get("caribbean") and a["label"] is not None]
    return 100.0 * sum(bool(a.get("caribbean")) for a in pairs) / len(pairs) if pairs else None


def match_score(clip: list[dict], twin: list[dict]) -> float | None:
    """% of markers with the same label as the twin (all markers; reported for reference)."""
    pairs = [(a["label"], b["label"]) for a, b in zip(clip, twin, strict=True)
             if a["label"] is not None and b["label"] is not None]
    return 100.0 * sum(a == b for a, b in pairs) / len(pairs) if pairs else None
