"""Recording sets and their checks (CUJ 2). No audio-device code here, so it is testable.

Sets (all from one session, same mic, position and gain):
  A  reference clips of about 6, 10, 20 and 60 s (one take each, exact transcript)
  B  10 held-out sentences, never given to any model (timbre ceiling)
  C  the author reading every sentence of eval/sentences/es-DO_v1.tsv (the "real twins")
  D  spontaneous answers (Phase 1.5 ref-spont reference; transcript typed later)
  E  Phase 2 training speech (recorded later, before fine-tuning)
"""

from __future__ import annotations

import csv
import hashlib
import json
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from cvt.config import REPO_ROOT

SAMPLE_RATE = 48_000
SUBTYPE = "PCM_24"
ROOM_TONE_SECONDS = 5
SETS = ("A", "B", "C", "D", "E")
PROMPT_FILES = {
    "A": REPO_ROOT / "eval" / "prompts" / "A_reference.tsv",
    "B": REPO_ROOT / "eval" / "prompts" / "B_heldout.tsv",
    "C": REPO_ROOT / "eval" / "sentences" / "es-DO_v1.tsv",
    "D": REPO_ROOT / "eval" / "prompts" / "D_spontaneous.tsv",
    "E": REPO_ROOT / "eval" / "prompts" / "E_training.tsv",
}
# Level limits (dBFS). Warnings, not errors: the author decides whether to redo.
PEAK_TOO_HOT = -3.0
PEAK_TOO_QUIET = -30.0
NOISE_TOO_LOUD = -50.0


@dataclass(frozen=True)
class Prompt:
    id: str
    text: str
    target_seconds: float | None = None
    kind: str = ""


def load_prompts(set_name: str, files: dict[str, Path] = PROMPT_FILES) -> list[Prompt]:
    path = files[set_name]
    if not path.exists():
        raise FileNotFoundError(f"No prompts for set {set_name}: {path.relative_to(REPO_ROOT)}")
    with open(path, encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    prompts = []
    for r in rows:
        target = r.get("target_seconds") or None
        prompts.append(Prompt(r["id"], r["text"], float(target) if target else None, r.get("kind", "")))
    ids = [p.id for p in prompts]
    if len(ids) != len(set(ids)):
        raise ValueError(f"Duplicate prompt ids in {path.name}")
    return prompts


def _dbfs(x: float) -> float:
    return round(20 * np.log10(max(x, 1e-10)), 1)


def analyze(audio: np.ndarray, sample_rate: int = SAMPLE_RATE) -> dict:
    """Length and levels of a mono float recording in [-1, 1]."""
    a = np.asarray(audio, dtype=np.float64).reshape(-1)
    if a.size == 0:
        return {"seconds": 0.0, "peak_dbfs": -200.0, "rms_dbfs": -200.0, "clipped_samples": 0}
    return {
        "seconds": round(a.size / sample_rate, 2),
        "peak_dbfs": _dbfs(float(np.max(np.abs(a)))),
        "rms_dbfs": _dbfs(float(np.sqrt(np.mean(a**2)))),
        "clipped_samples": int(np.sum(np.abs(a) >= 0.999)),
    }


def level_warnings(stats: dict, target_seconds: float | None = None) -> list[str]:
    w = []
    if stats["clipped_samples"] > 0:
        w.append(f"clipping ({stats['clipped_samples']} samples at full scale): lower the mic gain")
    elif stats["peak_dbfs"] > PEAK_TOO_HOT:
        w.append(f"peak {stats['peak_dbfs']} dBFS is very hot: lower the gain a little")
    if stats["peak_dbfs"] < PEAK_TOO_QUIET:
        w.append(f"peak {stats['peak_dbfs']} dBFS is too quiet: move closer or raise the gain")
    if target_seconds and stats["seconds"] < 0.6 * target_seconds:
        w.append(f"only {stats['seconds']} s, target is about {target_seconds:g} s")
    return w


def room_tone_warnings(stats: dict) -> list[str]:
    if stats["rms_dbfs"] > NOISE_TOO_LOUD:
        return [(f"room noise {stats['rms_dbfs']} dBFS is above {NOISE_TOO_LOUD} dBFS: "
                 "turn off fans/AC, close windows, or move away from noise")]
    return []


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class DuplicateAcrossSets(Exception):
    pass


class SetStore:
    """One recording set on disk: <recordings>/<set>/<id>.wav + manifest.json."""

    def __init__(self, recordings_dir: Path, set_name: str):
        if set_name not in SETS:
            raise ValueError(f"Unknown set {set_name}; use one of {', '.join(SETS)}")
        self.root = recordings_dir
        self.set = set_name
        self.dir = recordings_dir / set_name
        self.manifest_path = self.dir / "manifest.json"
        self.manifest = self._load()

    def _load(self) -> dict:
        if self.manifest_path.exists():
            return json.loads(self.manifest_path.read_text(encoding="utf-8"))
        return {"set": self.set, "sample_rate": SAMPLE_RATE, "subtype": SUBTYPE,
                "room_tone": None, "device": None, "takes": {}}

    def save(self) -> None:
        self.dir.mkdir(parents=True, exist_ok=True)
        tmp = self.manifest_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.manifest, indent=2, ensure_ascii=False), encoding="utf-8")
        tmp.replace(self.manifest_path)

    def done_ids(self) -> set[str]:
        return set(self.manifest["takes"])

    def wav_path(self, prompt_id: str) -> Path:
        return self.dir / f"{prompt_id}.wav"

    def other_set_hashes(self) -> dict[str, str]:
        """sha256 -> 'set/id' for every take in the OTHER sets."""
        out = {}
        for s in SETS:
            if s == self.set:
                continue
            m = self.root / s / "manifest.json"
            if m.exists():
                for pid, take in json.loads(m.read_text(encoding="utf-8"))["takes"].items():
                    out[take["sha256"]] = f"{s}/{pid}"
        return out

    def add_take(self, prompt: Prompt, wav: Path, stats: dict) -> dict:
        digest = sha256_file(wav)
        clash = self.other_set_hashes().get(digest)
        if clash:
            raise DuplicateAcrossSets(f"{wav.name} is identical to {clash}; sets must never overlap")
        take = {
            "text": prompt.text,
            "file": wav.name,
            "sha256": digest,
            "recorded": datetime.now(UTC).isoformat(timespec="seconds"),
            **stats,
        }
        self.manifest["takes"][prompt.id] = take
        self.save()
        return take


def check_no_overlap(recordings_dir: Path) -> list[str]:
    """Problems if any audio hash appears in more than one set."""
    seen: dict[str, str] = {}
    problems = []
    for s in SETS:
        m = recordings_dir / s / "manifest.json"
        if not m.exists():
            continue
        for pid, take in json.loads(m.read_text(encoding="utf-8"))["takes"].items():
            where = f"{s}/{pid}"
            if take["sha256"] in seen and not seen[take["sha256"]].startswith(f"{s}/"):
                problems.append(f"{where} is identical to {seen[take['sha256']]}")
            seen.setdefault(take["sha256"], where)
    return problems
