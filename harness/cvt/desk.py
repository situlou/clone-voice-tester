"""Gate 0 (`cvt desk`): decide from each model.yaml whether a model is worth installing.

Rules, in order (design item 14). The first that matches excludes the model:
  1. no official Spanish and no community Spanish weights -> NOT_SPANISH
  2. no zero-shot cloning                                  -> NO_ZERO_SHOT_CLONING
  3. weights not downloadable                               -> WEIGHTS_UNAVAILABLE
  4. a required CUDA-only dependency                        -> CUDA_ONLY_DEP:<pkg>
  5. Windows explicitly unsupported                         -> NO_WINDOWS
Otherwise the model is a `candidate` for Gate 1 (setup + smoke test).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from cvt.config import RESULTS_DIR, load_benchmark
from cvt.models import Model, validate
from cvt.privacy import clean_text


@dataclass(frozen=True)
class Decision:
    status: str
    reason: str | None
    evidence: str


def decide(spec: dict) -> Decision:
    es = spec["spanish"]
    if not es["official"] and not spec.get("community_weights_of"):
        return Decision("excluded", "NOT_SPANISH", es["evidence_quote"])
    clone = spec["cloning"]
    if not clone["zero_shot"]:
        return Decision("excluded", "NO_ZERO_SHOT_CLONING", clone.get("evidence_quote") or "")
    if not spec["weights"]["available"]:
        return Decision("excluded", "WEIGHTS_UNAVAILABLE", spec.get("notes", ""))
    for dep in spec["known_cuda_only_deps"]:
        if dep["required"]:
            return Decision("excluded", f"CUDA_ONLY_DEP:{dep['pkg']}", dep.get("note", ""))
    if spec["windows_supported"] is False:
        return Decision("excluded", "NO_WINDOWS", spec.get("notes", ""))
    return Decision("candidate", None, es["evidence_quote"])


def status_record(model: Model, decision: Decision, version: str) -> dict:
    spec = model.spec
    record = {
        "schema_version": 1,
        "benchmark_version": version,
        "id": model.id,
        "name": spec["name"],
        "stage": "desk",
        "status": decision.status,
        "reason": decision.reason,
        "evidence_quote": decision.evidence,
        "card_url": spec["spanish"]["card_url"],
        "checked": spec["spanish"]["checked"],
    }
    if spec.get("notes"):
        record["notes"] = spec["notes"]
    validate(record, "status", f"status of {model.id}")
    return record


def write_status(record: dict, results_dir: Path = RESULTS_DIR) -> Path:
    out = results_dir / record["benchmark_version"] / record["id"] / "status.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    text = clean_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n")
    out.write_text(text, encoding="utf-8", newline="\n")
    return out


def run_desk(models: list[Model], results_dir: Path = RESULTS_DIR) -> list[dict]:
    version = load_benchmark()["benchmark_version"]
    records = []
    for m in models:
        record = status_record(m, decide(m.spec), version)
        existing = results_dir / version / m.id / "status.json"
        later_stage = existing.is_file() and json.loads(existing.read_text(encoding="utf-8"))["stage"] != "desk"
        # A candidate that already went further keeps its later status; an exclusion always wins.
        if not (later_stage and record["status"] == "candidate"):
            write_status(record, results_dir)
        records.append(record)
    return records


def summary(records: list[dict]) -> str:
    width = max((len(r["id"]) for r in records), default=10)
    lines = [f"{'model':<{width}}  status     reason"]
    for r in records:
        lines.append(f"{r['id']:<{width}}  {r['status']:<9}  {r['reason'] or ''}")
    n = sum(r["status"] == "candidate" for r in records)
    lines.append(f"\n{n} of {len(records)} models go on to Gate 1 (setup + smoke test).")
    return "\n".join(lines)
