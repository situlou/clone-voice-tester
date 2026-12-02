"""`cvt reveal` (design item 19): matches finished blind sessions to models. Publishes averages only."""

from __future__ import annotations

import statistics
from pathlib import Path

from cvt.config import RESULTS_DIR, DataPaths
from cvt.models import validate
from cvt.rate import session as ses
from cvt.runner import write_json


def mapped(score: float) -> float:
    return (score - 1) * 25  # 1 -> 0 ... 5 -> 100


def _stats(scores: list[int], broken: int) -> dict:
    n = len(scores)
    return {"mean": round(statistics.mean(scores), 3) if n else None,
            "sd": round(statistics.stdev(scores), 3) if n > 1 else None,
            "n": n, "broken_rate": round(broken / (n + broken), 3) if n + broken else None,
            "score": round(mapped(statistics.mean(scores)), 1) if n else None}


def reveal(paths: DataPaths, version: str, results_dir: Path = RESULTS_DIR) -> dict:
    """Unfinished sessions stay blind. Repeats feed the consistency check, not the averages."""
    key = ses.load_key(paths)
    mine = {s: i for s, i in key["sessions"].items() if i["benchmark_version"] == version}
    done = [s for s in mine if ses.is_complete(paths, key, s)]
    if not done:
        raise ses.RateError("No finished rating session yet. Run: cvt rate --dimension accent")
    scores: dict[tuple[str, str], list[int]] = {}
    broken: dict[tuple[str, str], int] = {}
    diffs: dict[str, list[int]] = {}
    for s in done:
        dim, ratings = mine[s]["dimension"], ses.rated(paths, s)
        first: dict[tuple[str, str], int | None] = {}
        repeats = []
        for it in mine[s]["items"]:
            row = ratings[it["clip"]]
            value = None if row["broken"] == "1" else int(row["score"])
            if it["kind"] == "repeat":
                repeats.append(((it["id"], it["sentence"]), value))
                continue
            first[(it["id"], it["sentence"])] = value
            k = (it["id"], dim)
            if value is None:
                broken[k] = broken.get(k, 0) + 1
            else:
                scores.setdefault(k, []).append(value)
        diffs.setdefault(dim, []).extend(
            abs(v - first[k]) for k, v in repeats if v is not None and first.get(k) is not None)

    def stats(mid: str, dim: str) -> dict:
        return _stats(scores.get((mid, dim), []), broken.get((mid, dim), 0))

    dims = sorted({mine[s]["dimension"] for s in done})
    models = sorted({m for s in done for m in mine[s]["models"]})
    out: dict = {"models": {}, "unfinished": len(mine) - len(done)}
    for m in models:
        data = {"schema_version": 1, "benchmark_version": version, "id": m, "rater_id": ses.RATER,
                "dimensions": {d: stats(m, d) for d in dims}}
        validate(data, "ratings", f"ratings of {m}")
        write_json(results_dir / version / m / "ratings.json", data)
        out["models"][m] = data["dimensions"]
    out["checks"] = {"schema_version": 1, "benchmark_version": version, "rater_id": ses.RATER, "dimensions": {
        d: {"repeat_pairs": len(diffs[d]),
            "repeat_mean_abs_diff": round(statistics.mean(diffs[d]), 3) if diffs[d] else None,
            "hidden_reference": stats("_real", d), "low_anchor": stats("_anchor", d)} for d in dims}}
    write_json(results_dir / version / "rater_checks.json", out["checks"])
    return out
