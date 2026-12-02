"""`cvt setup _scoring` and `cvt score` (design items 7 and 31-38).

The scoring environment (scoring/, locked) is built under CVT_DATA_DIR/envs/_scoring and runs as a
separate process on stored clips. It writes aggregates to the data folder; this module checks them
(schema, no private keys, cleaned text) before copying them into results/.
"""

from __future__ import annotations

import csv
import json
import subprocess
import sys
from pathlib import Path

from cvt.config import REPO_ROOT, RESULTS_DIR, DataPaths, child_env, load_benchmark
from cvt.models import Model, validate
from cvt.privacy import FORBIDDEN_RESULT_KEYS, _find_keys
from cvt.runner import write_json

SCORING_DIR = REPO_ROOT / "scoring"
SENTENCES = REPO_ROOT / "eval" / "sentences"
READY = ".cvt-setup-ok"


class ScoreError(Exception):
    pass


def env_dir(paths: DataPaths) -> Path:
    return paths.envs / "_scoring"


def env_python(paths: DataPaths) -> Path:
    return env_dir(paths) / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")


def _lock_hash() -> str:
    import hashlib

    # Line endings are ignored: Git may rewrite them on checkout.
    return hashlib.sha256((SCORING_DIR / "uv.lock").read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def is_ready(paths: DataPaths) -> bool:
    marker = env_dir(paths) / READY
    return marker.is_file() and marker.read_text(encoding="utf-8").startswith(f"lock {_lock_hash()}")


def sentences(version: str) -> list[dict]:
    with open(SENTENCES / f"{version}.tsv", encoding="utf-8", newline="") as f:
        return [dict(r) for r in csv.DictReader(f, delimiter="\t")]


def build_job(paths: DataPaths, items: list[dict], bench: dict | None = None) -> dict:
    bench = bench or load_benchmark()
    v = bench["benchmark_version"]
    return {
        "benchmark": bench,
        "sentences": sentences(v),
        "data_dir": str(paths.root),
        "repo_dir": str(REPO_ROOT),
        "real": {"B": str(paths.recordings / "B"), "C": str(paths.recordings / "C")},
        "work_dir": str(paths.artifacts / v),
        "items": items,
    }


def _run(paths: DataPaths, job: dict, prepare: bool) -> int:
    job_file = paths.artifacts / job["benchmark"]["benchmark_version"] / "_scoring_job.json"
    job_file.parent.mkdir(parents=True, exist_ok=True)
    job_file.write_text(json.dumps(job, ensure_ascii=False, indent=1), encoding="utf-8")
    env = child_env(paths)
    env["HF_HUB_OFFLINE"] = "0" if prepare else "1"
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONUTF8"] = "1"
    env["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
    cmd = [str(env_python(paths)), "-m", "cvt_scoring", "--job", str(job_file)] + (["--prepare"] if prepare else [])
    log = paths.logs / "scoring.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    with open(log, "a", encoding="utf-8") as f:
        p = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                             encoding="utf-8", errors="replace")
        assert p.stdout is not None
        for line in p.stdout:
            f.write(line)
            if line.startswith("[score") or "Error" in line or "Traceback" in line:
                print(line.rstrip(), flush=True)
        return p.wait()


def setup(paths: DataPaths, timeout_s: float = 7200) -> None:
    """Builds envs/_scoring from scoring/uv.lock, then downloads every scorer and the floor voices."""
    env = child_env(paths)
    env["UV_PROJECT_ENVIRONMENT"] = str(env_dir(paths))
    r = subprocess.run(["uv", "sync", "--frozen", "--project", str(SCORING_DIR)], env=env,
                       capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout_s,
                       check=False)
    if r.returncode != 0:
        raise ScoreError(f"scoring environment build failed:\n{(r.stderr + r.stdout)[-2000:]}")
    if _run(paths, build_job(paths, []), prepare=True) != 0:
        raise ScoreError("downloading the scorers failed; see <data>/logs/scoring.log")
    (env_dir(paths) / READY).write_text(f"lock {_lock_hash()}\n", encoding="utf-8")


def clips_dir(paths: DataPaths, model: Model, version: str, gate: str, results_dir: Path = RESULTS_DIR) -> Path:
    record = results_dir / version / model.id / f"{gate}.json"
    if not record.is_file():
        raise ScoreError(f"{model.id}: no {gate} result yet (run `cvt {gate} {model.id}` first)")
    run = json.loads(record.read_text(encoding="utf-8"))
    if run["status"] != "ok":
        raise ScoreError(f"{model.id}: its {gate} did not finish ({run['reason']}); nothing to score")
    d = paths.artifacts / version / model.id / f"{gate}-{run['backend_requested']}"
    if not d.is_dir():
        raise ScoreError(f"{model.id}: clips folder missing: <data>/artifacts/{version}/{model.id}/{d.name}")
    return d


def publish(scores: dict, results_dir: Path = RESULTS_DIR) -> Path:
    """Schema and privacy checks, then results/<v>/<id>/scores.json."""
    validate(scores, "scores", f"scores of {scores['id']}")
    bad = _find_keys(scores, FORBIDDEN_RESULT_KEYS)
    if bad:
        raise ScoreError(f"scores of {scores['id']} contain private keys: {sorted(bad)}")
    return write_json(results_dir / scores["benchmark_version"] / scores["id"] / "scores.json", scores)


def score(models: list[Model], paths: DataPaths, gate: str = "run", self_check: bool = False,
          results_dir: Path = RESULTS_DIR) -> list[dict]:
    """Scores each model's stored clips. Only `run` (Gate 2) scores are published to results/."""
    if not is_ready(paths):
        raise ScoreError("the scoring environment is not set up for the current scoring/uv.lock: "
                         "run `cvt setup _scoring` first")
    bench = load_benchmark()
    v = bench["benchmark_version"]
    items, errors = [], []
    for m in models:
        try:
            items.append({"id": m.id, "gate": gate, "clips_dir": str(clips_dir(paths, m, v, gate, results_dir)),
                          "out_dir": str(paths.artifacts / v / m.id / f"scores-{gate}")})
        except ScoreError as e:
            errors.append(str(e))
    if self_check:
        items.append({"id": "_self", "gate": "real", "self_check": True, "clips_dir": "",
                      "out_dir": str(paths.artifacts / v / "_self" / "scores-real")})
    for e in errors:
        print(f"skip: {e}")
    if not items:
        raise ScoreError("nothing to score")
    _run(paths, build_job(paths, items, bench), prepare=False)
    out = []
    for item in items:
        f = Path(item["out_dir"]) / "scores.json"
        if not f.is_file():
            print(f"{item['id']}: scoring failed (see {Path(item['out_dir']).name}/error.txt in the data folder)")
            continue
        scores = json.loads(f.read_text(encoding="utf-8"))
        if gate == "run" and not item.get("self_check"):
            publish(scores, results_dir)
        elif item.get("self_check"):
            publish({**scores, "id": "_self"}, results_dir)
        out.append(scores)
    return out
