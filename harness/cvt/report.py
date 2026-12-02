"""`cvt report` (design item 20): writes the README tables and docs/RESULTS.md from results/ only."""

from __future__ import annotations

import json
from pathlib import Path

from cvt.config import REPO_ROOT, RESULTS_DIR
from cvt.models import Model
from cvt.privacy import clean_text

NOT_RUN = "not run"


class ReportError(Exception):
    pass


def _load(path: Path) -> dict | None:
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def load_results(version: str, results_dir: Path = RESULTS_DIR) -> dict[str, dict]:
    """id -> {status, smoke, run, scores, ratings}. Refuses files from another benchmark version."""
    out: dict[str, dict] = {}
    for folder in sorted(p for p in (results_dir / version).iterdir() if p.is_dir()):
        data = {n: _load(folder / f"{n}.json") for n in ("status", "smoke", "run", "scores", "ratings")}
        for name, d in data.items():
            if d and d["benchmark_version"] != version:
                raise ReportError(f"{folder.name}/{name}.json is from {d['benchmark_version']}, not {version}: "
                                  "results from different benchmark versions cannot share a table.")
        out[folder.name] = data
    return out


def kpis(r: dict) -> dict[str, float | None]:
    k = (r["scores"] or {}).get("kpi", {})
    d = (r["ratings"] or {}).get("dimensions", {})
    out = {"timbre": (k.get("timbre") or {}).get("mean"), "words": (k.get("words") or {}).get("mean"),
           "accent": (d.get("accent") or {}).get("score"), "natural": (d.get("natural") or {}).get("score")}
    vals = list(out.values())
    out["overall"] = None if None in vals else sum(vals) / 4
    return out


def _num(x: float | None, fmt: str = ".1f") -> str:
    return NOT_RUN if x is None else format(x, fmt)


def _cell(text: str) -> str:
    return " ".join(str(text).split()).replace("|", "\\|")


def _table(head: list[str], body: list[list[str]]) -> str:
    lines = ["| " + " | ".join(head) + " |", "| " + " | ".join("---" for _ in head) + " |"]
    return "\n".join(lines + ["| " + " | ".join(_cell(c) for c in row) + " |" for row in body])


def ranked(results: dict[str, dict]) -> list[tuple[str, dict, dict]]:
    rows = [(i, r, kpis(r)) for i, r in results.items() if r["run"] and r["run"]["status"] == "ok"]
    # Best Overall first; ties by Accent; models without an Overall last.
    return sorted(rows, key=lambda x: (x[2]["overall"] is None, -round(x[2]["overall"] or 0, 1),
                                       -(x[2]["accent"] or 0), x[0]))


def results_table(results: dict[str, dict], models: dict[str, Model]) -> str:
    body = []
    for n, (mid, r, k) in enumerate(ranked(results), 1):
        run = r["run"]
        vram = run.get("peak_vram_mb")
        body.append([str(n) if k["overall"] is not None else "–", models[mid].name, run["status"],
                     *(_num(k[x]) for x in ("overall", "timbre", "words", "accent", "natural")),
                     run["backend_requested"], _num(run.get("rtf_median"), ".2f"),
                     "n/a" if vram is None else f"{vram / 1024:.1f} GB", models[mid].spec["licence"], "no"])
    if not body:
        return "_No results yet._"
    return _table(["Rank", "Model", "Status", "Overall ↑", "Timbre ↑", "Words ↑", "Accent ↑", "Natural ↑", "Backend",
                   "Speed (RTF ↓)", "Peak VRAM", "Licence", "Fine-tuned"], body)


def excluded_table(results: dict[str, dict]) -> str:
    body = []
    for r in results.values():
        s = r["status"]
        if s and s["status"] in ("excluded", "failed"):
            evidence = s["evidence_quote"] or s.get("notes", "")
            body.append([s["name"], s["stage"], f"`{s['reason']}`",
                         evidence if len(evidence) <= 160 else evidence[:157] + "...", s["checked"]])
    return _table(["Model", "Stage", "Reason", "Evidence", "Date"], body) if body else "_No models excluded._"


def system_table(doctor: dict | None) -> str:
    if not doctor:
        return "_Run `cvt doctor` to fill this in._"
    w = doctor["windows"]
    gpu = max(doctor["gpus"], key=lambda g: g["vram_gb"]) if doctor["gpus"] else None
    rows = [["Windows", f"{w['release']} ({w['version']})"], ["CPU", doctor["cpu"]],
            ["GPU", f"{gpu['name']}, {gpu['vram_gb']} GB, driver {gpu['driver']}" if gpu else "none"],
            ["Checked", doctor["checked"][:10]]]
    return _table(["Item", "Value"], rows)


def details(results: dict[str, dict], checks: dict | None, version: str) -> str:
    def ms(s: dict | None, nd: int = 1) -> str:
        if not s or s["mean"] is None:
            return NOT_RUN
        sd = "" if s["sd"] is None else f" ± {s['sd']:.{nd}f}"
        return f"{s['mean']:.{nd}f}{sd} (n={s['n']})"

    auto, rated = [], []
    for mid, r in results.items():
        s = r["scores"]
        if s:
            t, w, a, u = s["timbre"]["similarity"], s["words"], s["accent_markers"], s["naturalness_utmos"]
            auto.append([mid, ms(s["kpi"]["timbre"]), ms(t["ecapa"], 3), ms(t["wavlm"], 3), ms(s["kpi"]["words"]),
                         ms(w["wer"], 3), ms(w["cer"], 3),
                         ms(a["features"]) if a["status"] == "ok" else "off", ms(u["model"], 2)])
        for dim, d in (r["ratings"] or {}).get("dimensions", {}).items():
            rated.append([mid, dim, ms(d, 2), _num(d["score"]), _num(d["broken_rate"], ".2f")])
    parts = [f"# Detailed results: {version}", "Generated by `cvt report`. Do not edit by hand. "
             "`_self` is the author's own recordings. Values are mean ± standard deviation.",
             "## Automatic scores",
             _table(["Model", "Timbre", "ECAPA similarity", "WavLM similarity", "Words", "WER", "CER",
                     "Accent markers", "UTMOS"], auto) if auto else "_None yet._",
             "## Blind ratings (1–5)",
             _table(["Model", "Dimension", "Rating", "Score (0–100)", "Broken rate"], rated) if rated else "_None yet._"]
    if checks:
        body, notes = [], []
        for dim, c in checks["dimensions"].items():
            body.append([dim, _num(c["repeat_mean_abs_diff"], ".2f"), str(c["repeat_pairs"]),
                         ms(c["hidden_reference"], 2), ms(c["low_anchor"], 2)])
            model_means = [r["ratings"]["dimensions"][dim]["mean"] for r in results.values()
                           if r["ratings"] and dim in r["ratings"]["dimensions"]]
            anchor, low = c["low_anchor"]["mean"], [m for m in model_means if m is not None]
            if anchor is not None and low and anchor >= min(low):
                notes.append(f"- **{dim}: the low-anchor check failed.** The low-quality clip should get the lowest "
                             f"rating, but it got {anchor:.1f} (lowest model average: {min(low):.1f}).")
        parts += ["## Rater checks", _table(["Dimension", "Repeat difference", "Repeat pairs", "Real voice",
                                             "Low anchor"], body)]
        if notes:
            parts.append("\n".join(notes))
    return "\n\n".join(parts) + "\n"


def replace_block(text: str, name: str, content: str) -> str:
    start, end = f"<!-- cvt:{name}:start -->", f"<!-- cvt:{name}:end -->"
    if text.count(start) != 1 or text.count(end) != 1 or text.index(start) > text.index(end):
        raise ReportError(f"README.md needs exactly one {start} ... {end} block.")
    return text[:text.index(start) + len(start)] + "\n" + content + "\n" + text[text.index(end):]


def report(version: str, models: list[Model], results_dir: Path = RESULTS_DIR, repo: Path = REPO_ROOT) -> list[Path]:
    results = load_results(version, results_dir)
    readme, out = repo / "README.md", repo / "docs" / "RESULTS.md"
    text = readme.read_text(encoding="utf-8")
    for name, content in (("results", results_table(results, {m.id: m for m in models})),
                          ("excluded", excluded_table(results)),
                          ("system", system_table(_load(results_dir / "system" / "doctor.json")))):
        text = replace_block(text, name, clean_text(content))
    checks = _load(results_dir / version / "rater_checks.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(clean_text(details(results, checks, version)), encoding="utf-8", newline="\n")
    readme.write_text(text, encoding="utf-8", newline="\n")
    return [readme, out]
