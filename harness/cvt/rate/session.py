"""Blind rating sessions. Everything here lives in the private ratings folder.

ratings/key.json            session -> seed, dimension and which clip is which (the answer key)
ratings/clips/<session>/    the audio, copied under random ids
ratings/<session>.csv       one row per click
"""

from __future__ import annotations

import csv
import json
import os
import random
import secrets
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import soundfile as sf

from cvt.config import RESULTS_DIR, DataPaths

DIMENSIONS = ("accent", "natural")
PHASES = ("base", "variants")
FIELDS = ["session", "time", "clip", "rater_id", "dimension", "score", "broken"]
LOW_PASS_HZ = 1000  # Phase 1 used 3500, which barely changed the author's recordings
REPEAT_SHARE = 0.10
RATER = "author"


class RateError(Exception):
    pass


def load_key(paths: DataPaths) -> dict:
    f = paths.ratings / "key.json"
    return json.loads(f.read_text(encoding="utf-8")) if f.is_file() else {"schema_version": 1, "sessions": {}}


def _save_key(paths: DataPaths, key: dict) -> None:
    paths.ratings.mkdir(parents=True, exist_ok=True)
    tmp = paths.ratings / "key.json.tmp"
    tmp.write_text(json.dumps(key, indent=1), encoding="utf-8")
    os.replace(tmp, paths.ratings / "key.json")


def rows(paths: DataPaths, session: str) -> list[dict]:
    f = paths.ratings / f"{session}.csv"
    if not f.is_file():
        return []
    with open(f, encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def rated(paths: DataPaths, session: str) -> dict[str, dict]:
    """clip id -> its row. The first rating of a clip counts."""
    out: dict[str, dict] = {}
    for r in rows(paths, session):
        out.setdefault(r["clip"], r)
    return out


def is_complete(paths: DataPaths, key: dict, session: str) -> bool:
    return len(rated(paths, session)) >= len(key["sessions"][session]["items"])


def record(paths: DataPaths, session: str, dimension: str, clip: str, score: int | None, broken: bool) -> None:
    f = paths.ratings / f"{session}.csv"
    new = not f.is_file()
    with open(f, "a", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, FIELDS)
        if new:
            w.writeheader()
        w.writerow({"session": session, "time": datetime.now(UTC).isoformat(timespec="seconds"), "clip": clip,
                    "rater_id": RATER, "dimension": dimension, "score": "" if broken else score,
                    "broken": int(broken)})


def phase_of(info: dict) -> str:
    return info.get("phase", "base")


def run_models(version: str, results_dir: Path = RESULTS_DIR, phase: str = "base") -> list[str]:
    """Ids whose full run finished. Phase "variants": every variant plus its base model."""
    out = []
    for f in sorted((results_dir / version).glob("*/run.json")):
        if json.loads(f.read_text(encoding="utf-8"))["status"] == "ok":
            out.append(f.parent.name)
    bases = [i for i in out if "@" not in i]
    if phase == "base":
        return bases
    variants = [i for i in out if "@" in i]
    return [b for b in bases if any(v.split("@")[0] == b for v in variants)] + variants


def low_pass(audio: np.ndarray, sr: int, cutoff: float = LOW_PASS_HZ) -> np.ndarray:
    spec = np.fft.rfft(audio)
    spec[np.fft.rfftfreq(len(audio), 1 / sr) > cutoff] = 0
    return np.fft.irfft(spec, len(audio))


def plan(models: list[str], sents: list[str], seed: int) -> list[dict]:
    """The shuffled list of items: model clips, hidden references, one low anchor, about 10% repeats."""
    rng = random.Random(seed)
    items = [{"kind": "model", "id": m, "sentence": s} for m in models for s in sents]
    n_repeats = max(1, round(len(items) * REPEAT_SHARE))
    items += [{"kind": "reference", "id": "_real", "sentence": s} for s in sents]
    items.append({"kind": "anchor", "id": "_anchor", "sentence": rng.choice(sents)})
    rng.shuffle(items)
    # Repeat clips from the first half, placed in the second half, so a repeat is never back to back.
    half = len(items) // 2
    early = [i for i in items[:half] if i["kind"] == "model"]
    for it in rng.sample(early, min(n_repeats, len(early))):
        items.insert(rng.randint(half + 1, len(items)), {**it, "kind": "repeat"})
    return items


def source(paths: DataPaths, version: str, item: dict, seed: int) -> Path:
    base = paths.artifacts / version
    if item["id"].startswith("_"):
        return base / "_real" / "C" / "norm48" / f"{item['sentence']}.wav"
    return base / item["id"] / "scores-run" / "norm48" / f"{item['sentence']}_s{seed}.wav"


def create(paths: DataPaths, dimension: str, bench: dict, results_dir: Path = RESULTS_DIR,
           seed: int | None = None, phase: str = "base") -> str:
    version = bench["benchmark_version"]
    models = run_models(version, results_dir, phase)
    if not models:
        raise RateError("Nothing to rate yet. Run: cvt run --all (or cvt variant for --phase variants)")
    seed = secrets.randbits(32) if seed is None else seed
    items = plan(models, bench["rating_sentences"], seed)
    clip_seed = bench["seeds"]["rating"][0]
    missing = sorted({i["id"] for i in items if not source(paths, version, i, clip_seed).is_file()})
    if missing:
        raise RateError(f"Clips are missing for {', '.join(missing)}. Run: cvt score --all")
    session = f"{dimension}-{datetime.now(UTC):%Y%m%d-%H%M%S}-{secrets.token_hex(2)}"
    folder = paths.ratings / "clips" / session
    folder.mkdir(parents=True)
    for it in items:
        it["clip"] = secrets.token_hex(4)
        audio, sr = sf.read(str(source(paths, version, it, clip_seed)))
        if it["kind"] == "anchor":
            audio = low_pass(audio, sr)
        sf.write(str(folder / f"{it['clip']}.wav"), np.clip(audio, -1, 1), sr, subtype="PCM_16")
    key = load_key(paths)
    key["sessions"][session] = {"dimension": dimension, "benchmark_version": version, "order_seed": seed, "phase": phase,
                                "models": models, "items": items}
    _save_key(paths, key)
    return session


def open_session(paths: DataPaths, dimension: str, bench: dict, results_dir: Path = RESULTS_DIR,
                 phase: str = "base") -> tuple[str, bool]:
    """Resumes the unfinished session of this dimension, or starts one. Returns (session, resumed)."""
    if dimension not in DIMENSIONS:
        raise RateError(f"--dimension must be one of: {', '.join(DIMENSIONS)}")
    if phase not in PHASES:
        raise RateError(f"--phase must be one of: {', '.join(PHASES)}")
    key = load_key(paths)
    for s, info in key["sessions"].items():
        if phase_of(info) == phase and info["dimension"] == dimension and info["benchmark_version"] == bench["benchmark_version"] \
                and not is_complete(paths, key, s):
            return s, True
    return create(paths, dimension, bench, results_dir, phase=phase), False
