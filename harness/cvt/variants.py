"""Phase 1.5 (design items 51-54): `cvt variants --pick` and `cvt variant`.

A variant changes only the job's inputs: the reference clip or the sentence texts. Its results use the id
<model>@<variant>. Scoring always uses the standard sentences.
"""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from pathlib import Path

import yaml

from cvt.config import REPO_ROOT, RESULTS_DIR, DataPaths, load_benchmark
from cvt.models import Model
from cvt.recording import SetStore
from cvt.runner import (
    DEFAULT_MAX_REF,
    Limits,
    RunError,
    Variant,
    full_run,
    sentences,
    write_json,
    write_stage_status,
)

VARIANTS_FILE = REPO_ROOT / "eval" / "variants.yaml"
NAMES = ("ref-long", "ref-spont", "text-respelled")


@dataclass(frozen=True)
class NotApplicable:
    reason: str


def load_config(path: Path = VARIANTS_FILE) -> dict:
    cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
    version = load_benchmark()["benchmark_version"]
    if cfg["benchmark_version"] != version:
        raise RunError(f"{path.name} is for {cfg['benchmark_version']}, not {version}")
    return cfg


def base_id(run_id: str) -> str:
    return run_id.split("@")[0]


def as_variant(model: Model, name: str) -> Model:
    """The same model under the variant's result id (for scoring stored clips)."""
    return Model(f"{model.id}@{name}", model.folder, model.spec)


def pick(version: str, cfg: dict, results_dir: Path = RESULTS_DIR) -> list[str]:
    """Top models by Accent (ties by Overall), plus the always-included ones that finished Phase 1."""
    from cvt.report import kpis, load_results

    rows = {i: kpis(r) for i, r in load_results(version, results_dir).items()
            if "@" not in i and "+" not in i and r["run"] and r["run"]["status"] == "ok"}
    rated = [i for i in rows if rows[i]["accent"] is not None]
    rated.sort(key=lambda i: (-rows[i]["accent"], -(rows[i]["overall"] or 0), i))
    if not rated:
        raise RunError("No model has an Accent rating yet. Run: cvt rate, then cvt reveal")
    picks = rated[:cfg["pick"]["top"]]
    picks += [i for i in cfg["pick"]["always"] if i in rows and i not in picks]
    write_json(results_dir / version / "phase15_picks.json",
               {"schema_version": 1, "benchmark_version": version, "picks": picks})
    return picks


def load_picks(version: str, results_dir: Path = RESULTS_DIR) -> list[str]:
    f = results_dir / version / "phase15_picks.json"
    if not f.is_file():
        raise RunError("No pick list yet. Run: cvt variants --pick")
    return json.loads(f.read_text(encoding="utf-8"))["picks"]


def _reference(spec: dict, paths: DataPaths) -> dict:
    store = SetStore(paths.recordings, spec["set"])
    take = store.manifest["takes"].get(spec["take"])
    if not take:
        raise RunError(f"{spec['take']} is not recorded. Run: cvt record --set {spec['set']}")
    text = take["text"]
    if spec["set"] == "D":  # spontaneous: the manifest text is only the question
        f = store.dir / f"{spec['take']}.txt"
        text = f.read_text(encoding="utf-8").strip() if f.is_file() else ""
        if not text:
            raise RunError(f"{spec['take']} needs a transcript checked by the author in "
                           f"<data>/data/recordings/D/{spec['take']}.txt")
    return {"id": spec["take"], "wav": str(store.wav_path(spec["take"])), "transcript": text,
            "seconds": take["seconds"]}


def _respelled(spec: dict) -> list[dict]:
    if spec["author_checked"] is not True:
        raise RunError("The author must check every respelled sentence first, then set author_checked: true "
                       "in eval/variants.yaml")
    with open(REPO_ROOT / spec["sentences"], encoding="utf-8", newline="") as f:
        rows = {r["id"]: r["text"] for r in csv.DictReader(f, delimiter="\t")}
    standard = sentences()
    if set(rows) != {s["id"] for s in standard} or not all(rows.values()):
        raise RunError("The respelled file must have a text for every sentence id of the standard file")
    return [{"id": s["id"], "text": rows[s["id"]]} for s in standard]


def build(model: Model, name: str, cfg: dict, paths: DataPaths) -> Variant | NotApplicable:
    if name not in cfg["variants"]:
        raise RunError(f"Unknown variant {name}. Known: {', '.join(cfg['variants'])}")
    spec = cfg["variants"][name]
    if name == "text-respelled":
        return Variant(name, sentences=_respelled(spec))
    if name == "ref-long":
        limit = cfg["used_reference_seconds"].get(model.id) or model.spec["cloning"].get("max_ref_seconds")
        if limit and limit <= DEFAULT_MAX_REF:
            return NotApplicable(f"n/a: the model uses at most {limit:g} s of reference audio")
    return Variant(name, reference=_reference(spec, paths))


def run(model: Model, name: str, paths: DataPaths, results_dir: Path = RESULTS_DIR, force: bool = False,
        limits: Limits | None = None, python=None, cfg: dict | None = None) -> dict | NotApplicable:
    v = build(model, name, cfg or load_config(), paths)
    if isinstance(v, NotApplicable):
        write_stage_status(model, load_benchmark()["benchmark_version"], "run", False, "VARIANT_NOT_APPLICABLE",
                           v.reason, results_dir, variant=name)
        return v
    return full_run(model, paths, limits=limits, results_dir=results_dir, python=python, force=force, variant=v)
