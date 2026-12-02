"""Timbre floor voices: 20 other Spanish speakers (Multilingual LibriSpeech, Spanish test split).

The utterances used are pinned in eval/anchors/timbre_floor.tsv (speaker_id, utterance id), so
every run compares against the same audio. `pick()` chose them once: per speaker, the first
PER_SPEAKER utterances (by id) that last 6-20 s.
"""

from __future__ import annotations

import csv
import io
from pathlib import Path

import numpy as np
import soundfile as sf

PER_SPEAKER = 3


def download(cfg: dict, cache_dir: Path) -> Path:
    from huggingface_hub import hf_hub_download

    return Path(hf_hub_download(cfg["hf_dataset"], cfg["file"], repo_type="dataset", revision=cfg["revision"],
                                cache_dir=str(cache_dir)))


def _table(parquet: Path, columns: list[str]):
    import pyarrow.parquet as pq

    return pq.read_table(str(parquet), columns=columns)


def pick(parquet: Path, per_speaker: int = PER_SPEAKER) -> list[tuple[str, str]]:
    t = _table(parquet, ["speaker_id", "id", "audio_duration"]).to_pylist()
    chosen: dict[str, list[str]] = {}
    for row in sorted(t, key=lambda r: r["id"]):
        if 6.0 <= row["audio_duration"] <= 20.0:
            ids = chosen.setdefault(str(row["speaker_id"]), [])
            if len(ids) < per_speaker:
                ids.append(row["id"])
    return [(spk, uid) for spk in sorted(chosen, key=int) for uid in chosen[spk]]


def write_tsv(rows: list[tuple[str, str]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write("# Timbre floor: Multilingual LibriSpeech (CC-BY-4.0), Spanish test split, pinned in\n")
        f.write("# eval/benchmark.yaml. Changing this list changes benchmark_version.\n")
        f.write("speaker_id\tutterance_id\n")
        f.writelines(f"{spk}\t{uid}\n" for spk, uid in rows)


def read_tsv(path: Path) -> list[tuple[str, str]]:
    lines = [ln for ln in path.read_text(encoding="utf-8").splitlines() if ln and not ln.startswith("#")]
    return [(r["speaker_id"], r["utterance_id"]) for r in csv.DictReader(lines, delimiter="\t")]


def load_audio(parquet: Path, rows: list[tuple[str, str]]) -> list[tuple[str, np.ndarray, int]]:
    """(speaker_id, mono float audio, sample rate) for each pinned utterance."""
    wanted = {uid for _, uid in rows}
    t = _table(parquet, ["speaker_id", "id", "audio"]).to_pylist()
    found = {r["id"]: r for r in t if r["id"] in wanted}
    missing = wanted - set(found)
    if missing:
        raise RuntimeError(f"floor utterances not in the dataset file: {sorted(missing)[:5]}")
    out = []
    for spk, uid in rows:
        audio, sr = sf.read(io.BytesIO(found[uid]["audio"]["bytes"]), always_2d=False)
        out.append((spk, np.asarray(audio, dtype=np.float64), sr))
    return out
