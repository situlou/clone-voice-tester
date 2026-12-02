"""Scoring entry point, run by `cvt score` as a separate process in envs/_scoring.

python -m cvt_scoring --job job.json      score the clips listed in the job
python -m cvt_scoring --prepare --job ..   download every scorer and the floor voices (online)

job.json: {"benchmark": {...eval/benchmark.yaml...}, "sentences": [{id, kind, text, markers}],
           "data_dir": ..., "real": {"B": dir, "C": dir}, "work_dir": ...,
           "items": [{"id": ..., "clips_dir": ..., "out_dir": ...}], "self_check": bool}

Per item it writes <out_dir>/scores.json (aggregates only: safe to publish after the harness checks
it) and <out_dir>/details.json (per clip, with transcripts: private, stays in the data folder).
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
import traceback
from pathlib import Path

import numpy as np

from cvt_scoring import (
    accent_markers,
    anchors,
    kpi,
    normalize,
    text_norm,
    timbre,
    words,
)
from cvt_scoring.naturalness import Utmos

CLIP_RE = re.compile(r"^(?P<sid>S\d+)_s(?P<seed>\d+)\.wav$")


def log(msg: str) -> None:
    print(f"[score {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def versions(cfg: dict) -> dict:
    import importlib.metadata as md

    pkgs = ["torch", "torchaudio", "speechbrain", "transformers", "faster-whisper", "jiwer", "soxr", "pyloudnorm"]
    return {
        "normalize": normalize.VERSION,
        "text_norm": text_norm.VERSION,
        "packages": {p: md.version(p) for p in pkgs},
        "ecapa": cfg["timbre"]["ecapa"]["revision"],
        "wavlm": cfg["timbre"]["wavlm"]["revision"],
        "whisper": cfg["words"]["whisper"]["revision"],
        "phoneme_recognizer": cfg["accent_markers"]["recognizer"]["revision"],
        "utmos": cfg["naturalness"]["utmos"]["repo"],
    }


class Scorer:
    """Loads every scoring model once; caches results for the real recordings."""

    def __init__(self, job: dict):
        self.job = job
        self.cfg = job["benchmark"]["scoring"]
        self.cache = Path(job["data_dir"]) / "cache"
        self.work = Path(job["work_dir"])
        self.sentences = {s["id"]: s for s in job["sentences"]}
        n = self.cfg["normalize"]
        self.norm = normalize.Settings(n["lufs"], n["trim_db"], n["trim_pad_ms"])
        log("loading scorers (ECAPA, WavLM-sv, Whisper large-v3, wav2vec2 phonemes, UTMOS22)")
        self.encoders = [timbre.Ecapa(self.cfg["timbre"]["ecapa"], self.cache),
                         timbre.WavLM(self.cfg["timbre"]["wavlm"], self.cache)]
        self.asr = words.Transcriber(self.cfg["words"], self.cache)
        self.markers = accent_markers.Checker(self.cfg["accent_markers"], self.cache)
        self.utmos = Utmos(self.cfg["naturalness"]["utmos"], self.cache)
        self._real = None

    # ---- audio ---------------------------------------------------------------------------------
    def norm16(self, src: Path, dest_dir: Path) -> np.ndarray:
        out16, out48 = dest_dir / "norm16" / src.name, dest_dir / "norm48" / src.name
        if out16.is_file() and out48.is_file() and out16.stat().st_mtime >= src.stat().st_mtime:
            import soundfile as sf

            return sf.read(str(out16), dtype="float32")[0]
        return normalize.normalize_file(src, out16, out48, self.norm)

    # ---- real recordings (anchors, twins) ------------------------------------------------------
    def real(self) -> dict:
        if self._real is not None:
            return self._real
        real_dir = self.work / "_real"
        cache_file = real_dir / "real.json"
        key = json.dumps(versions(self.cfg), sort_keys=True)
        b_files = sorted(Path(self.job["real"]["B"]).glob("B*.wav"))
        c_files = sorted(Path(self.job["real"]["C"]).glob("S*.wav"))
        if len(b_files) < 2:
            raise RuntimeError("set B needs at least 2 recordings (timbre ceiling)")
        b_audio = [self.norm16(f, real_dir / "B") for f in b_files]
        c_audio = {f.stem: self.norm16(f, real_dir / "C") for f in c_files}

        emb_b = {e.name: np.stack([e.embed(a) for a in b_audio]) for e in self.encoders}
        floor_file = self.cache / "scoring" / "floor_embeddings.npz"
        if floor_file.is_file():
            emb_floor = dict(np.load(floor_file))
        else:
            log("embedding the 60 floor utterances (once)")
            parquet = anchors.download(self.cfg["timbre"]["floor"], self.cache / "hf" / "hub")
            rows = anchors.read_tsv(Path(self.job["repo_dir"]) / self.cfg["timbre"]["floor"]["utterances"])
            floor16 = [normalize.normalize(a, sr, self.norm)[normalize.SCORE_SR] for _, a, sr in
                       anchors.load_audio(parquet, rows)]
            emb_floor = {e.name: np.stack([e.embed(a) for a in floor16]) for e in self.encoders}
            floor_file.parent.mkdir(parents=True, exist_ok=True)
            np.savez(floor_file, **emb_floor)
        anchor = {e.name: {"ceiling": timbre.ceiling(emb_b[e.name]),
                           "floor": timbre.floor(emb_b[e.name], emb_floor[e.name])} for e in self.encoders}

        cached = json.loads(cache_file.read_text(encoding="utf-8")) if cache_file.is_file() else {}
        twins = cached.get("twins", {}) if cached.get("key") == key else {}
        for sid, audio in c_audio.items():
            if sid in twins or sid not in self.sentences:
                continue
            log(f"real twin {sid}")
            s = self.sentences[sid]
            text = self.asr(audio)
            twins[sid] = {"transcript": text, **words.error_rates(s["text"], text),
                          "markers": self.markers.labels(s["text"], accent_markers.parse_markers(s["markers"]), audio),
                          "utmos": self.utmos(audio)}
        real_dir.mkdir(parents=True, exist_ok=True)
        cache_file.write_text(json.dumps({"key": key, "twins": twins}, ensure_ascii=False, indent=1), encoding="utf-8")

        labelled = [m for t in twins.values() for m in t["markers"] if m.get("label") is not None]
        features = sum(m["caribbean"] for m in labelled)
        detection = features / len(labelled) if labelled else 0.0
        self._real = {"emb_b": emb_b, "anchor": anchor, "twins": twins, "c_audio": c_audio,
                      "marker_detection": detection, "marker_features": features, "markers_labelled": len(labelled),
                      "markers_enabled": features >= int(self.cfg["accent_markers"]["min_self_features"]),
                      "utmos_real": kpi.stats(t["utmos"] for t in twins.values())}
        return self._real

    # ---- one model -----------------------------------------------------------------------------
    def score_item(self, item: dict) -> dict:
        real = self.real()
        clips_dir, out_dir = Path(item["clips_dir"]), Path(item["out_dir"])
        clips = sorted(p for p in clips_dir.glob("*.wav") if CLIP_RE.match(p.name))
        if item.get("self_check"):
            clips = sorted(Path(self.job["real"]["C"]).glob("S*.wav"))
        if not clips:
            raise RuntimeError(f"no clips named Sxx_s<seed>.wav in {clips_dir}")
        details = []
        for path in clips:
            if item.get("self_check"):
                sid, seed = path.stem, 0
            else:
                m = CLIP_RE.match(path.name)
                sid, seed = m["sid"], int(m["seed"])
            if sid not in self.sentences or sid not in real["twins"]:
                log(f"skip {path.name}: no sentence or no real twin")
                continue
            s, twin = self.sentences[sid], real["twins"][sid]
            audio = self.norm16(path, out_dir)
            row: dict = {"clip": path.name, "sentence": sid, "seed": seed, "seconds": round(len(audio) / normalize.SCORE_SR, 2)}
            sims = {e.name: timbre.mean_similarity(e.embed(audio), real["emb_b"][e.name]) for e in self.encoders}
            row["timbre_similarity"] = sims
            row["timbre"] = float(np.mean([kpi.timbre_score(sims[n], **real["anchor"][n]) for n in sims]))
            text = self.asr(audio)
            er = words.error_rates(s["text"], text)
            row.update(transcript=text, wer=er["wer"], cer=er["cer"], wer_real=twin["wer"], cer_real=twin["cer"],
                       words=kpi.words_score(er["wer"], twin["wer"], float(self.cfg["words"]["max_worse"])))
            labels = self.markers.labels(s["text"], accent_markers.parse_markers(s["markers"]), audio)
            row["markers"] = labels
            row["accent_markers"] = accent_markers.feature_score(labels, twin["markers"])
            row["marker_match"] = accent_markers.match_score(labels, twin["markers"])
            row["utmos"] = self.utmos(audio)
            details.append(row)
            log(f"{item['id']} {path.name}: timbre {row['timbre']:.0f} words {row['words']:.0f} "
                f"markers {row['accent_markers'] if row['accent_markers'] is None else round(row['accent_markers'])} "
                f"utmos {row['utmos']:.2f}")
        return self.summary(item, details, real)

    def summary(self, item: dict, details: list[dict], real: dict) -> dict:
        out_dir = Path(item["out_dir"])
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "details.json").write_text(json.dumps(details, ensure_ascii=False, indent=1), encoding="utf-8")
        enc_names = [e.name for e in self.encoders]
        utmos = kpi.stats(r["utmos"] for r in details)
        ur = real["utmos_real"]["mean"]
        scores = {
            "schema_version": 1,
            "benchmark_version": self.job["benchmark"]["benchmark_version"],
            "id": item["id"],
            "gate": item.get("gate"),
            "clips": len(details),
            "kpi": {
                "timbre": kpi.stats(r["timbre"] for r in details),
                "words": kpi.stats(r["words"] for r in details),
                "accent": None,   # blind rating (cvt rate / cvt reveal)
                "natural": None,  # blind rating
            },
            "timbre": {
                "similarity": {n: kpi.stats(r["timbre_similarity"][n] for r in details) for n in enc_names},
                "anchors": {n: {k: round(v, 4) for k, v in real["anchor"][n].items()} for n in enc_names},
            },
            "words": {"wer": kpi.stats(r["wer"] for r in details), "cer": kpi.stats(r["cer"] for r in details),
                      "wer_real": kpi.stats(r["wer_real"] for r in details),
                      "cer_real": kpi.stats(r["cer_real"] for r in details)},
            "accent_markers": {
                "status": "ok" if real["markers_enabled"] else "disabled",
                "author_features": real["marker_features"],
                "author_markers": real["markers_labelled"],
                "features": kpi.stats(r["accent_markers"] for r in details if r["accent_markers"] is not None),
                "match": kpi.stats(r["marker_match"] for r in details if r["marker_match"] is not None),
                "clip_features_rate": round(
                    sum(m.get("caribbean", False) for r in details for m in r["markers"])
                    / max(1, sum(m.get("label") is not None for r in details for m in r["markers"])), 3),
                "reason": None if real["markers_enabled"] else
                f"the recognizer found only {real['marker_features']} Caribbean features in the author's own set C "
                f"(needs {int(self.cfg['accent_markers']['min_self_features'])})",
            },
            "naturalness_utmos": {"model": utmos, "real": real["utmos_real"],
                                  "ratio": round(utmos["mean"] / ur, 3) if utmos["mean"] and ur else None},
            "versions": versions(self.cfg),
        }
        (out_dir / "scores.json").write_text(json.dumps(scores, ensure_ascii=False, indent=2), encoding="utf-8")
        return scores


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="cvt_scoring")
    ap.add_argument("--job", required=True)
    ap.add_argument("--prepare", action="store_true", help="download scorers and floor voices, then exit")
    a = ap.parse_args(argv)
    job = json.loads(Path(a.job).read_text(encoding="utf-8"))
    import torch

    torch.set_num_threads(os.cpu_count() or 4)
    try:
        scorer = Scorer(job)
        if a.prepare:
            scorer.real()
            log("prepared: scorers downloaded, floor embedded, real twins scored")
            return 0
        failed = 0
        for item in job["items"]:
            try:
                s = scorer.score_item(item)
                k = s["kpi"]
                log(f"{item['id']}: timbre {k['timbre']['mean']} words {k['words']['mean']} ({s['clips']} clips)")
            except Exception:  # noqa: BLE001 - one model's failure must not stop the others
                failed += 1
                err = traceback.format_exc()
                Path(item["out_dir"]).mkdir(parents=True, exist_ok=True)
                (Path(item["out_dir"]) / "error.txt").write_text(err, encoding="utf-8")
                log(f"{item['id']}: FAILED\n{err}")
        return 1 if failed else 0
    except Exception:  # noqa: BLE001
        traceback.print_exc()
        return 2


if __name__ == "__main__":
    sys.exit(main())
