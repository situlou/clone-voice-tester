"""Job runner: `cvt setup`, `cvt smoke` (Gate 1) and `cvt run` (Gate 2) (design item 16).

The model runs in its own process: <env>/python models/<id>/adapter.py --job job.json. It talks back
only through progress.jsonl and result.json. Timers:
  load        from start until the `loaded` event          (benchmark.yaml limits_minutes.load)
  sentence    since the last event, after loading           (limits_minutes.sentence)
  generation  total since `loaded`                          (limits_minutes.generation, the 20-minute rule)
When a timer expires the whole process tree is killed and the status is TIMEBOX_EXCEEDED.
"""

from __future__ import annotations

import json
import statistics
import subprocess
import sys
import time
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

from cvt import envs
from cvt.config import RESULTS_DIR, DataPaths, load_benchmark
from cvt.logs import log_event
from cvt.models import Model, validate
from cvt.monitor import Monitor
from cvt.privacy import clean_text
from cvt.recording import SetStore, load_prompts

FALLBACK_REASONS = ("CUDA_ONLY_DEP", "INSTALL_FAILED", "OOM", "DRIVER_CRASH", "BACKEND_LIMIT")
DEFAULT_MAX_REF = 20.0
EXIT_GRACE_S = 30.0  # after the adapter's `done` event


class RunError(Exception):
    pass


@dataclass
class Limits:
    load_s: float
    sentence_s: float
    generation_s: float
    setup_s: float

    @classmethod
    def from_benchmark(cls, bench: dict) -> Limits:
        m = bench["limits_minutes"]
        return cls(m["load"] * 60, m["sentence"] * 60, m["generation"] * 60, m["setup"] * 60)


@dataclass
class Outcome:
    status: str                      # ok | partial | failed
    reason: str | None
    result: dict = field(default_factory=dict)
    peaks: dict = field(default_factory=dict)
    generation_seconds: float | None = None
    exit_code: int | None = None


@dataclass(frozen=True)
class Variant:
    """Phase 1.5: inputs swapped into a full run. None keeps the Phase 1 input."""
    name: str
    reference: dict | None = None
    sentences: list[dict] | None = None


def run_id(model: Model, variant: Variant | None) -> str:
    return f"{model.id}@{variant.name}" if variant else model.id


# ---------------------------------------------------------------- job building

def choose_reference(recordings: Path, max_ref: float | None) -> dict:
    """The longest set-A take (A1-A3) that fits the model's limit. A4 (60 s) is for Phase 1.5."""
    store = SetStore(recordings, "A")
    limit = max_ref or DEFAULT_MAX_REF
    takes = [(pid, t) for pid, t in store.manifest["takes"].items() if pid != "A4"]
    if not takes:
        raise RunError("Set A is not recorded. Run: cvt record --set A")
    fitting = [(pid, t) for pid, t in takes if t["seconds"] <= limit * 1.15] or [min(takes, key=lambda x: x[1]["seconds"])]
    pid, take = max(fitting, key=lambda x: x[1]["seconds"])
    return {"id": pid, "wav": str(store.wav_path(pid)), "transcript": take["text"], "seconds": take["seconds"]}


def sentences(ids: list[str] | None = None) -> list[dict]:
    rows = load_prompts("C")
    chosen = [p for p in rows if ids is None or p.id in ids]
    if ids and len(chosen) != len(ids):
        raise RunError(f"Unknown sentence id in {ids}")
    return [{"id": p.id, "text": p.text} for p in chosen]


def build_job(model: Model, backend: str, sents: list[dict], seeds: list[int], reference: dict,
              out_dir: Path, limits: Limits, version: str) -> dict:
    job = {
        "schema_version": 1,
        "benchmark_version": version,
        "model_id": model.id,
        "backend": backend,
        "seeds": seeds,
        "reference": reference,
        "sentences": sents,
        "output_dir": str(out_dir),
        "timeout_per_sentence_s": limits.sentence_s,
        "settings": model.spec.get("settings", {}),
    }
    validate(job, "job", f"job for {model.id}")
    return job


# ---------------------------------------------------------------- process control

def kill_tree(proc: subprocess.Popen) -> None:
    if proc.poll() is not None:
        return
    if sys.platform == "win32":
        subprocess.run(["taskkill", "/T", "/F", "/PID", str(proc.pid)], capture_output=True, check=False)
    else:  # pragma: no cover
        proc.kill()
    try:
        proc.wait(timeout=15)
    except subprocess.TimeoutExpired:  # pragma: no cover
        proc.kill()


def _read_events(path: Path, offset: int) -> tuple[list[dict], int]:
    if not path.exists():
        return [], offset
    with open(path, encoding="utf-8") as f:
        f.seek(offset)
        chunk = f.read()
        new_offset = f.tell()
    done, _, partial = chunk.rpartition("\n")
    events = [json.loads(line) for line in done.splitlines() if line.strip()]
    return events, new_offset - len(partial.encode("utf-8"))


def driver_reset_since(start: datetime) -> bool:
    """True if Windows logged a display driver reset (TDR, event 4101) since `start`."""
    if sys.platform != "win32":
        return False
    when = start.strftime("%Y-%m-%dT%H:%M:%S.000Z")
    q = f"*[System[(EventID=4101) and TimeCreated[@SystemTime>='{when}']]]"
    p = subprocess.run(["wevtutil", "qe", "System", f"/q:{q}", "/c:1", "/f:text"],
                       capture_output=True, text=True, check=False)
    return bool(p.stdout.strip())


def run_job(python: Path | str, adapter: Path, job: dict, env: dict, limits: Limits,
            mode: str = "--job", poll_s: float = 0.2) -> Outcome:
    out = Path(job["output_dir"])
    out.mkdir(parents=True, exist_ok=True)
    for stale in ("progress.jsonl", "result.json"):
        (out / stale).unlink(missing_ok=True)
    job_path = out / "job.json"
    job_path.write_text(json.dumps(job, indent=2, ensure_ascii=False), encoding="utf-8")
    log = open(out / "adapter.log", "w", encoding="utf-8", errors="replace")  # noqa: SIM115
    flags = subprocess.CREATE_NEW_PROCESS_GROUP if sys.platform == "win32" else 0
    started = datetime.now(UTC)
    proc = subprocess.Popen([str(python), str(adapter), mode, str(job_path)], env=env, cwd=str(adapter.parent),
                            stdout=log, stderr=subprocess.STDOUT, creationflags=flags)
    mon = Monitor(proc.pid).start()
    t_start = time.monotonic()
    t_loaded = t_last = t_done = None
    offset = 0
    reason = None
    try:
        while True:
            events, offset = _read_events(out / "progress.jsonl", offset)
            now = time.monotonic()
            for e in events:
                if e["event"] == "loaded":
                    t_loaded = t_last = now
                elif e["event"] == "clip_done":
                    t_last = now
                elif e["event"] == "done":
                    t_done = now
            if proc.poll() is not None:
                break
            if t_done is not None:
                # result.json is written; a process stuck in shutdown is not the model's failure.
                if now - t_done > EXIT_GRACE_S:
                    kill_tree(proc)
                    break
            elif t_loaded is None and now - t_start > limits.load_s:
                reason = "TIMEBOX_EXCEEDED:load"
            elif t_loaded is not None and now - t_loaded > limits.generation_s:
                reason = "TIMEBOX_EXCEEDED"
            elif t_last is not None and now - t_last > limits.sentence_s:
                reason = "TIMEBOX_EXCEEDED:sentence"
            if reason:
                kill_tree(proc)
                break
            time.sleep(poll_s)
    finally:
        peaks = mon.stop()
        log.close()
    end = t_done if t_done is not None else time.monotonic()
    gen_s = round(end - t_loaded, 2) if t_loaded is not None else None
    result_file = out / "result.json"
    result = json.loads(result_file.read_text(encoding="utf-8")) if result_file.exists() else {}
    if reason:
        status = "partial" if result.get("per_clip") else "failed"
        return Outcome(status, reason, result, peaks, gen_s, proc.returncode)
    if not result:
        crash = "DRIVER_CRASH" if driver_reset_since(started) else "MODEL_CRASH"
        tail = (out / "adapter.log").read_text(encoding="utf-8", errors="replace")[-2500:]
        return Outcome("failed", crash, {"error_excerpt": tail}, peaks, gen_s, proc.returncode)
    return Outcome(result["status"], result.get("reason_code"), result, peaks, gen_s, proc.returncode)


# ---------------------------------------------------------------- reporting

def rtf_median(per_clip: list[dict]) -> float | None:
    """Median compute/audio ratio, measured warm.

    With several seeds, the first seed's pass is the warm-up (GPU kernels compile the first time they
    see each shape, ~35 s each with MIOpen) and is left out. With one seed, the first clip is left
    out when at least 3 remain. The median then ignores a single remaining slow clip.
    """
    seeds = sorted({c.get("seed", 0) for c in per_clip})
    if len(seeds) > 1:
        clips = [c for c in per_clip if c.get("seed", 0) != seeds[0]]
    else:
        clips = per_clip[1:] if len(per_clip) > 3 else per_clip
    ratios = [c["seconds_compute"] / c["seconds_audio"] for c in clips if c.get("seconds_audio")]
    return round(statistics.median(ratios), 3) if ratios else None


def full_run_audio_seconds(recordings: Path) -> float:
    """How much audio a full run produces: the author's set-C takes, x number of full seeds."""
    takes = SetStore(recordings, "C").manifest["takes"]
    if takes:
        return sum(t["seconds"] for t in takes.values())
    return sum(0.07 * len(s["text"]) for s in sentences())  # fallback estimate before set C exists


def project_minutes(rtf: float | None, audio_seconds: float, seeds: int) -> float | None:
    return None if rtf is None else round(rtf * audio_seconds * seeds / 60, 1)


def write_json(path: Path, data: dict) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(clean_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n"), encoding="utf-8",
                    newline="\n")
    return path


def write_stage_status(model: Model, version: str, stage: str, ok: bool, reason: str | None,
                       note: str, results_dir: Path, variant: str | None = None) -> None:
    from cvt.desk import write_status

    record = {"schema_version": 1, "benchmark_version": version, "id": f"{model.id}@{variant}" if variant else model.id,
              "name": f"{model.name} @{variant}" if variant else model.name,
              "stage": stage, "status": "ok" if ok else "failed", "reason": reason,
              "evidence_quote": "", "card_url": model.spec["spanish"]["card_url"],
              "checked": datetime.now(UTC).date().isoformat()}
    if note:
        record["notes"] = clean_text(note)[:500]
    validate(record, "status", f"status of {model.id}")
    write_status(record, results_dir)


# ---------------------------------------------------------------- commands

def setup(model: Model, backend: str, paths: DataPaths, limits: Limits | None = None,
          results_dir: Path = RESULTS_DIR) -> tuple[bool, str | None, str]:
    bench = load_benchmark()
    limits = limits or Limits.from_benchmark(bench)
    version = bench["benchmark_version"]
    log_event(paths.logs, model.id, "setup", "start", backend=backend)
    built = envs.build_env(paths, model, backend, limits.setup_s)
    if not built.ok:
        log_event(paths.logs, model.id, "setup", "failed", backend=backend, reason=built.reason, detail=built.detail)
        return False, built.reason, built.detail
    got = envs.download_weights(paths, model)
    if not got.ok:
        log_event(paths.logs, model.id, "setup", "failed", backend=backend, reason=got.reason, detail=got.detail)
        return False, got.reason, got.detail
    # Prefetch: load once, online, so the model fetches any other files it needs into the cache.
    ref = choose_reference(paths.recordings, model.spec["cloning"].get("max_ref_seconds"))
    out = paths.artifacts / version / model.id / f"_setup-{backend}"
    job = build_job(model, backend, sentences()[:1], [0], ref, out, limits, version)
    prefetch_limits = Limits(limits.setup_s, limits.sentence_s, limits.generation_s, limits.setup_s)
    outcome = run_job(envs.env_python(envs.env_dir(paths, model, backend)), model.folder / "adapter.py", job,
                      envs.adapter_env(paths, offline=False, backend=backend, bench=bench), prefetch_limits,
                      mode="--prefetch")
    if outcome.status != "ok":
        reason = outcome.reason or "MODEL_ERROR"
        detail = outcome.result.get("error_excerpt") or ""
        log_event(paths.logs, model.id, "setup", "failed", backend=backend, reason=reason, detail=detail)
        return False, reason, detail
    rev = envs.hf_revision(paths, model.spec["weights"].get("hf_id"))
    envs.mark_ready(paths, model, backend, f"revision {rev}; device {outcome.result.get('device_actual')}")
    pinned = rev and envs.pin_revision(model, rev)
    log_event(paths.logs, model.id, "setup", "ok", backend=backend, revision=rev,
              device=outcome.result.get("device_actual"))
    note = f"backend {backend}; device {outcome.result.get('device_actual')}"
    write_stage_status(model, version, "setup", True, None, note, results_dir)
    return True, None, f"device {outcome.result.get('device_actual')}" + (f"; pinned revision {rev}" if pinned else "")


def gate_one(model: Model, gate: str, backend: str, paths: DataPaths, limits: Limits, bench: dict, ref: dict,
             python: Path | str | None = None, variant: Variant | None = None) -> tuple[Outcome, int]:
    """One attempt on one backend. Returns the outcome and the number of clips the job asked for."""
    version = bench["benchmark_version"]
    out = paths.artifacts / version / run_id(model, variant) / f"{gate}-{backend}"
    if variant and variant.sentences:
        sents = variant.sentences
    else:
        sents = sentences(bench["smoke_sentences"] if gate == "smoke" else None)
    seeds = bench["seeds"]["smoke" if gate == "smoke" else "full"]
    if gate == "run":  # clips from an earlier attempt must never be scored as part of this one
        for stale in out.glob("S*_s*.wav"):
            stale.unlink()
    job = build_job(model, backend, sents, seeds, ref, out, limits, version)
    python = python or envs.env_python(envs.env_dir(paths, model, backend))
    outcome = run_job(python, model.folder / "adapter.py", job,
                      envs.adapter_env(paths, offline=True, backend=backend, bench=bench), limits)
    return outcome, len(sents) * len(seeds)


def smoke(model: Model, paths: DataPaths, backends: list[str] | None = None, limits: Limits | None = None,
          results_dir: Path = RESULTS_DIR, python: Path | str | None = None) -> dict:
    """Gate 1: 3 sentences, two passes, on each backend in order until one works."""
    return _run_gate("smoke", model, paths, backends or model.spec["backends"], limits, results_dir, python)


def full_run(model: Model, paths: DataPaths, limits: Limits | None = None, results_dir: Path = RESULTS_DIR,
             python: Path | str | None = None, force: bool = False, variant: Variant | None = None) -> dict:
    """Gate 2: every sentence x 3 seeds, starting on the backend that passed Gate 1."""
    folder = results_dir / load_benchmark()["benchmark_version"] / model.id
    if not (folder / "smoke.json").is_file():
        raise RunError(f"{model.id}: no smoke result yet. Run: cvt smoke {model.id}")
    gate1 = json.loads((folder / "smoke.json").read_text(encoding="utf-8"))
    if gate1["status"] != "ok":
        raise RunError(f"{model.id}: did not pass Gate 1 ({gate1['reason']}), so the full run is refused.")
    rid = run_id(model, variant)
    if (folder.parent / rid / "run.json").is_file() and not force:
        raise RunError(f"{rid}: already has a full run. Use --force to replace it and its clips.")
    backends = model.spec["backends"]
    used = gate1["backend_requested"]
    backends = backends[backends.index(used):] if used in backends else [used]
    return _run_gate("run", model, paths, backends, limits, results_dir, python, variant)


def _run_gate(gate: str, model: Model, paths: DataPaths, backends: list[str], limits: Limits | None,
              results_dir: Path, python: Path | str | None, variant: Variant | None = None) -> dict:
    rid = run_id(model, variant)
    bench = load_benchmark()
    limits = limits or Limits.from_benchmark(bench)
    version = bench["benchmark_version"]
    attempts = []
    run: dict = {}
    setup_error = ""
    for backend in backends:
        if python is None and not envs.is_ready(paths, model, backend):
            ok, reason, detail = setup(model, backend, paths, limits, results_dir)
            if not ok:
                setup_error = detail
                attempts.append({"backend": backend, "stage": "setup", "reason": reason})
                if reason and reason.startswith(FALLBACK_REASONS):
                    continue
                break
        ref = (variant and variant.reference) or choose_reference(
            paths.recordings, model.spec["cloning"].get("max_ref_seconds"))
        o, expected = gate_one(model, gate, backend, paths, limits, bench, ref, python, variant)
        r = o.result
        rtf = rtf_median(r.get("per_clip", []))
        device = r.get("device_actual")
        projected = project_minutes(rtf, full_run_audio_seconds(paths.recordings), len(bench["seeds"]["full"]))
        reason = o.reason
        if gate == "run" and o.status == "ok" and len(r.get("per_clip", [])) != expected:
            reason = "INCOMPLETE"
        if gate == "smoke" and o.status == "ok" and projected is not None and projected > limits.generation_s / 60:
            reason = "TIMEBOX_EXCEEDED:projected"
        run = {
            "schema_version": 1, "benchmark_version": version, "id": rid, "gate": gate,
            "status": "ok" if o.status == "ok" and not reason else "failed", "reason": reason,
            "backend_requested": backend, "device_actual": device,
            "silent_cpu_fallback": backend in ("rocm", "directml") and bool(device) and device.startswith("cpu"),
            "reference_seconds": ref["seconds"], "load_seconds": r.get("load_seconds"),
            "generation_seconds": o.generation_seconds, "clips": len(r.get("per_clip", [])),
            "sample_rate": r.get("sample_rate"), "rtf_median": rtf, "projected_full_run_minutes": projected,
            "peak_vram_mb": o.peaks.get("peak_vram_mb"), "peak_ram_mb": o.peaks.get("peak_ram_mb"),
            "versions": r.get("versions", {}), "model_revision": model.spec["weights"].get("revision"),
            "error_excerpt": clean_text(r.get("error_excerpt") or "")[-1500:] or None,
            "attempts": attempts,
        }
        attempts.append({"backend": backend, "stage": gate, "reason": reason})
        log_event(paths.logs, rid, gate, run["status"], backend=backend, reason=reason,
                  rtf=rtf, projected=projected, device=device)
        if run["status"] == "ok" or not (reason and reason.startswith(FALLBACK_REASONS)):
            break
    if not run:
        run = {"schema_version": 1, "benchmark_version": version, "id": rid, "gate": gate,
               "status": "failed", "reason": attempts[-1]["reason"] if attempts else "NO_BACKEND",
               "error_excerpt": clean_text(setup_error)[-1500:] or None, "attempts": attempts}
    validate(run, "run", f"run of {rid}")
    write_json(results_dir / version / rid / f"{gate}.json", run)
    write_stage_status(model, version, gate, run["status"] == "ok", run["reason"],
                       f"backend {run.get('backend_requested')}, device {run.get('device_actual')}", results_dir,
                       variant.name if variant else None)
    return run
