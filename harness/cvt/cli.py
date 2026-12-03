"""cvt command line.

Available: init, install-tools, doctor, privacy-check, record, desk, setup, smoke, run, score, rate, reveal,
report, variants, variant.
The other commands in the design (ft-smoke, finetune, clean) arrive in later build steps.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Annotated

import typer

app = typer.Typer(add_completion=False, no_args_is_help=True,
                  help="clone-voice-tester: Dominican Spanish voice-cloning benchmark.")


@app.command()
def init(
    data_dir: Annotated[Path, typer.Option(
        "--data-dir", help=r"Private data folder for THIS computer, outside the repo, e.g. F:\cvt")],
) -> None:
    """Set up this computer: choose the private data folder (saved in cvt.local.yaml)."""
    from cvt.config import LOCAL_CONFIG, ConfigError, check_data_dir, write_local_config
    from cvt.doctor import git_state

    try:
        path = check_data_dir(str(data_dir), "--data-dir", create=True)
    except ConfigError as e:
        typer.echo(f"Error: {e}", err=True)
        raise typer.Exit(1) from None
    if " " in str(path):
        typer.echo("Warning: the path has spaces; some model build scripts break on them.", err=True)
    write_local_config(path)
    git = git_state(LOCAL_CONFIG.parent)
    typer.echo(f"Data folder: {path}  (saved in {LOCAL_CONFIG.name}, not committed)")
    typer.echo(f"Privacy hook: {git.get('hooks_path') or 'not active - ' + git.get('note', '')}")
    typer.echo("Next: uv run --project harness cvt doctor --probe-backends")


@app.command()
def record(
    set_name: Annotated[str | None, typer.Option(
        "--set", "-s", help="Recording set: A (reference), B (held-out), C (test sentences), "
                            "D (spontaneous), E (training).")] = None,
    device: Annotated[int | None, typer.Option("--device", "-d", help="Input device number.")] = None,
    list_devices: Annotated[bool, typer.Option("--list-devices", help="Show microphones.")] = False,
    redo: Annotated[list[str] | None, typer.Option("--redo", help="Re-record this prompt id.")] = None,
    redo_all: Annotated[bool, typer.Option("--redo-all", help="Re-record every prompt in the set.")] = False,
    room_tone: Annotated[bool, typer.Option("--room-tone", help="Measure the room noise again.")] = False,
    show_status: Annotated[bool, typer.Option("--status", help="Show what is recorded.")] = False,
) -> None:
    """Record your voice, prompt by prompt (saved to the private data folder)."""
    from cvt.config import ConfigError, DataPaths, data_dir
    from cvt.record import RecordError, record_set, status
    from cvt.record import list_devices as devices

    try:
        if list_devices:
            typer.echo(devices())
            return
        paths = DataPaths(data_dir())
        if show_status or not set_name:
            typer.echo(status(paths.recordings))
            if not set_name:
                typer.echo("\nStart with:  cvt record --set A   (see docs/RECORDING.md)")
            return
        name = set_name.upper()
        if redo_all:
            from cvt.recording import load_prompts

            redo = [p.id for p in load_prompts(name)]
        record_set(paths.recordings, name, device, redo, room_tone=room_tone or redo_all)
    except (ConfigError, RecordError, FileNotFoundError, ValueError) as e:
        typer.echo(f"Error: {e}", err=True)
        raise typer.Exit(1) from None
    except (KeyboardInterrupt, EOFError):
        typer.echo("\nStopped. Kept takes are saved.")


@app.command("install-tools")
def install_tools(
    tool: Annotated[list[str] | None, typer.Argument(help="Only these tools (default: all).")] = None,
    force: Annotated[bool, typer.Option("--force", help="Reinstall even if present.")] = False,
) -> None:
    """Install external programs (e.g. espeak-ng) inside the project, like npm install."""
    from cvt.install_tools import ToolError, install_all

    try:
        for line in install_all(tool, force=force):
            typer.echo(line)
    except ToolError as e:
        typer.echo(f"Error: {e}", err=True)
        raise typer.Exit(1) from None


@app.command()
def desk(
    model_ids: Annotated[list[str] | None, typer.Argument(help="Only these model ids (default: all).")] = None,
) -> None:
    """Gate 0: decide from each models/<id>/model.yaml which models are worth installing."""
    from cvt.desk import run_desk, summary
    from cvt.models import ModelError, discover, select

    try:
        records = run_desk(select(discover(), model_ids))
    except ModelError as e:
        typer.echo(f"Error: {e}", err=True)
        raise typer.Exit(1) from None
    typer.echo(summary(records))
    typer.echo("Written to results/<version>/<id>/status.json")


def _model_and_paths(model_id: str):
    from cvt.config import DataPaths, data_dir
    from cvt.models import discover, select

    return select(discover(include_dummy=True), [model_id])[0], DataPaths(data_dir())


@app.command()
def setup(
    model_id: Annotated[str, typer.Argument(help="Model id, e.g. voxcpm2.")],
    backend: Annotated[str | None, typer.Option("--backend", "-b", help="rocm, directml or cpu.")] = None,
) -> None:
    """Build a model's environment and download its weights (several GB)."""
    from cvt.config import ConfigError
    from cvt.models import ModelError
    from cvt.runner import RunError
    from cvt.runner import setup as do_setup

    if model_id == "_scoring":
        from cvt.config import DataPaths, data_dir
        from cvt.scoring import ScoreError
        from cvt.scoring import setup as setup_scoring

        try:
            typer.echo("Setting up the scoring environment and downloading the scorers (about 5 GB) ...")
            setup_scoring(DataPaths(data_dir()))
            typer.echo("  ok: scoring environment ready")
        except (ConfigError, ScoreError) as e:
            typer.echo(f"Error: {e}", err=True)
            raise typer.Exit(1) from None
        return
    try:
        model, paths = _model_and_paths(model_id)
        for b in [backend] if backend else model.spec["backends"]:
            typer.echo(f"Setting up {model.id} [{b}] ... (this can take a long time)")
            ok, reason, detail = do_setup(model, b, paths)
            typer.echo(f"  {'ok' if ok else 'FAILED ' + str(reason)}: {detail[-600:]}")
            if ok:
                break
    except (ConfigError, ModelError, RunError) as e:
        typer.echo(f"Error: {e}", err=True)
        raise typer.Exit(1) from None


@app.command()
def smoke(
    model_id: Annotated[str, typer.Argument(help="Model id, e.g. voxcpm2.")],
    backend: Annotated[str | None, typer.Option("--backend", "-b", help="Only this backend.")] = None,
) -> None:
    """Gate 1: 3 sentences with your set-A reference; measures device, speed and memory."""
    from cvt.config import ConfigError
    from cvt.models import ModelError
    from cvt.runner import RunError
    from cvt.runner import smoke as do_smoke

    try:
        model, paths = _model_and_paths(model_id)
        run = do_smoke(model, paths, [backend] if backend else None)
    except (ConfigError, ModelError, RunError) as e:
        typer.echo(f"Error: {e}", err=True)
        raise typer.Exit(1) from None
    typer.echo(f"{model.id}: {run['status']}" + (f" ({run['reason']})" if run["reason"] else ""))
    for key in ("backend_requested", "device_actual", "silent_cpu_fallback", "load_seconds", "rtf_median",
                "projected_full_run_minutes", "peak_vram_mb", "peak_ram_mb"):
        if key in run:
            typer.echo(f"  {key}: {run[key]}")
    if run.get("error_excerpt"):
        typer.echo("  error (last lines):\n    " + "\n    ".join(run["error_excerpt"].splitlines()[-8:]))
    typer.echo(f"Clips (private): <data>/artifacts/{run['benchmark_version']}/{model.id}/smoke-*/")
    raise typer.Exit(0 if run["status"] == "ok" else 1)


@app.command()
def run(
    model_ids: Annotated[list[str] | None, typer.Argument(help="Model ids; omit with --all.")] = None,
    all_models: Annotated[bool, typer.Option(
        "--all", help="Every model that passed Gate 1 and has no full run.")] = False,
    force: Annotated[bool, typer.Option("--force", help="Replace an existing full run and its clips.")] = False,
) -> None:
    """Gate 2: all sentences x 3 seeds, at most 20 minutes of generation per model."""
    import json

    from cvt.config import ConfigError, DataPaths, data_dir
    from cvt.models import ModelError, discover, select
    from cvt.runner import RunError, full_run

    if bool(model_ids) == all_models:
        typer.echo("Name models or pass --all (not both).", err=True)
        raise typer.Exit(2)
    try:
        paths = DataPaths(data_dir())
        if all_models:
            def passed(m) -> bool:
                f = _gate_record(m, "smoke")
                return f.is_file() and json.loads(f.read_text(encoding="utf-8"))["status"] == "ok"

            models = [m for m in discover() if passed(m) and (force or not _gate_record(m, "run").is_file())]
        else:
            models = select(discover(include_dummy=True), model_ids)
    except (ConfigError, ModelError) as e:
        typer.echo(f"Error: {e}", err=True)
        raise typer.Exit(1) from None
    failed = False
    for m in models:
        typer.echo(f"{m.id}: generating ...")
        try:
            r = full_run(m, paths, force=force)
        except (ConfigError, ModelError, RunError) as e:
            failed = True
            typer.echo(f"Error: {e}", err=True)
            continue
        failed = failed or r["status"] != "ok"
        typer.echo(f"{m.id}: {r['status']}" + (f" ({r['reason']})" if r["reason"] else "")
                   + f", {r.get('clips', 0)} clips, {r.get('generation_seconds')} s of generation, "
                   f"speed {r.get('rtf_median')}, device {r.get('device_actual')}")
    raise typer.Exit(1 if failed else 0)


@app.command()
def score(
    model_ids: Annotated[list[str] | None, typer.Argument(help="Model ids; omit with --all.")] = None,
    all_models: Annotated[bool, typer.Option("--all", help="Every model whose clips exist.")] = False,
    gate: Annotated[str, typer.Option("--gate", help="run (published) or smoke (preview, private).")] = "run",
    self_check: Annotated[bool, typer.Option("--self-check", help="Also score your own set C (the ceiling).")] = False,
) -> None:
    """Score stored clips: timbre, words, accent markers, UTMOS (separate scoring environment)."""
    from cvt.config import ConfigError, DataPaths, data_dir
    from cvt.models import ModelError, discover, select
    from cvt.scoring import ScoreError
    from cvt.scoring import score as do_score
    from cvt.variants import NAMES, as_variant, base_id

    if gate not in ("run", "smoke"):
        typer.echo("--gate must be run or smoke", err=True)
        raise typer.Exit(2)
    try:
        found = discover()
        if all_models:
            models = found + [as_variant(m, n) for m in found for n in NAMES]
        else:
            by_base = [(i, select(found, [base_id(i)])[0]) for i in model_ids or []]
            models = [as_variant(m, i.split("@", 1)[1]) if "@" in i else m for i, m in by_base]
        if not models and not self_check:
            typer.echo("Name models or pass --all.", err=True)
            raise typer.Exit(2)
        if all_models:
            models = [m for m in models if _gate_record(m, gate).is_file()]
        results = do_score(models, DataPaths(data_dir()), gate=gate, self_check=self_check)
    except (ConfigError, ModelError, ScoreError) as e:
        typer.echo(f"Error: {e}", err=True)
        raise typer.Exit(1) from None
    typer.echo(f"\n{'model':<14} {'clips':>5} {'timbre':>7} {'words':>6} {'markers':>8} {'UTMOS':>6} {'(real)':>6}")
    for s in results:
        k, mk, ut = s["kpi"], s["accent_markers"], s["naturalness_utmos"]
        markers = f"{mk['features']['mean']:.0f}" if mk["status"] == "ok" and mk["features"]["mean"] is not None else "off"
        typer.echo(f"{s['id']:<14} {s['clips']:>5} {k['timbre']['mean']:>7.1f} {k['words']['mean']:>6.1f} "
                   f"{markers:>8} {ut['model']['mean']:>6.2f} {ut['real']['mean']:>6.2f}")
    if gate == "smoke":
        typer.echo("(smoke preview: not written to results/)")


@app.command()
def rate(
    dimension: Annotated[str, typer.Option("--dimension", help="accent or natural (separate sessions).")],
    phase: Annotated[str, typer.Option("--phase", help="base, or variants (Phase 1.5).")] = "base",
    no_browser: Annotated[bool, typer.Option("--no-browser", help="Only print the page address.")] = False,
) -> None:
    """Rate the clips blind in a local web page. An unfinished session resumes."""
    from cvt.config import ConfigError, DataPaths, data_dir, load_benchmark
    from cvt.rate.server import serve
    from cvt.rate.session import RateError, open_session

    try:
        paths = DataPaths(data_dir())
        session, resumed = open_session(paths, dimension, load_benchmark(), phase=phase)
    except (ConfigError, RateError) as e:
        typer.echo(f"Error: {e}", err=True)
        raise typer.Exit(1) from None
    typer.echo(f"{'Resuming' if resumed else 'New'} session {session}")
    serve(paths, session, open_browser=not no_browser)


@app.command()
def reveal() -> None:
    """Match your finished blind ratings to the models (writes averages to results/)."""
    from cvt.config import ConfigError, DataPaths, data_dir, load_benchmark
    from cvt.rate.session import RateError
    from cvt.reveal import reveal as do_reveal

    try:
        out = do_reveal(DataPaths(data_dir()), load_benchmark()["benchmark_version"])
    except (ConfigError, RateError) as e:
        typer.echo(f"Error: {e}", err=True)
        raise typer.Exit(1) from None
    for mid, dims in out["models"].items():
        typer.echo(f"{mid:<14} " + "  ".join(f"{d}: {v['score']} (n={v['n']})" for d, v in dims.items()))
    checks = [(p, d, c) for p, x in out["checks"].items() for d, c in x["dimensions"].items()]
    for p, d, c in checks:
        typer.echo(f"check {p} {d}: your real voice {c['hidden_reference']['score']}, low anchor {c['low_anchor']['score']}, "
                   f"repeat difference {c['repeat_mean_abs_diff']} ({c['repeat_pairs']} pairs)")
    if out["unfinished"]:
        typer.echo(f"{out['unfinished']} unfinished session(s) not included.")


@app.command()
def variants(
    do_pick: Annotated[bool, typer.Option("--pick", help="Choose the models again from the results.")] = False,
) -> None:
    """Phase 1.5: list the models that get the cheap accent fixes."""
    from cvt.config import load_benchmark
    from cvt.report import ReportError
    from cvt.runner import RunError
    from cvt.variants import NAMES, load_config, load_picks, pick

    try:
        version = load_benchmark()["benchmark_version"]
        picks = pick(version, load_config()) if do_pick else load_picks(version)
    except (RunError, ReportError) as e:
        typer.echo(f"Error: {e}", err=True)
        raise typer.Exit(1) from None
    typer.echo(f"Models: {', '.join(picks)}\nVariants: {', '.join(NAMES)}")


@app.command()
def variant(
    model_id: Annotated[str, typer.Argument(help="A model from `cvt variants`.")],
    name: Annotated[str, typer.Option("--name", help="ref-long, ref-spont or text-respelled.")],
    force: Annotated[bool, typer.Option("--force", help="Replace an earlier run of this variant.")] = False,
) -> None:
    """Phase 1.5: full run of one variant, then its automatic scores."""
    from cvt.config import ConfigError, DataPaths, data_dir, load_benchmark
    from cvt.models import ModelError, discover, select
    from cvt.runner import RunError
    from cvt.scoring import ScoreError
    from cvt.scoring import score as run_scoring
    from cvt.variants import NotApplicable, as_variant, load_picks
    from cvt.variants import run as do_run

    try:
        paths = DataPaths(data_dir())
        picks = load_picks(load_benchmark()["benchmark_version"])
        if model_id not in picks:
            raise RunError(f"{model_id} is not in the pick list: {', '.join(picks)}")
        model = select(discover(), [model_id])[0]
        typer.echo(f"{model_id}@{name}: generating ...")
        r = do_run(model, name, paths, force=force)
        if isinstance(r, NotApplicable):
            typer.echo(f"{model_id}@{name}: {r.reason}")
            return
        typer.echo(f"{r['id']}: {r['status']}" + (f" ({r['reason']})" if r["reason"] else "")
                   + f", {r.get('clips', 0)} clips, {r.get('generation_seconds')} s, device {r.get('device_actual')}")
        if r["status"] != "ok":
            raise typer.Exit(1)
        for s in run_scoring([as_variant(model, name)], paths):
            typer.echo(f"{s['id']}: timbre {s['kpi']['timbre']['mean']:.1f}, words {s['kpi']['words']['mean']:.1f}")
    except (ConfigError, ModelError, RunError, ScoreError) as e:
        typer.echo(f"Error: {e}", err=True)
        raise typer.Exit(1) from None


@app.command()
def report() -> None:
    """Write the README tables and docs/RESULTS.md from the result files."""
    from cvt.config import load_benchmark
    from cvt.models import ModelError, discover
    from cvt.report import ReportError
    from cvt.report import report as do_report

    try:
        for path in do_report(load_benchmark()["benchmark_version"], discover()):
            typer.echo(f"Written: {path.name}")
    except (ModelError, ReportError) as e:
        typer.echo(f"Error: {e}", err=True)
        raise typer.Exit(1) from None


def _gate_record(model, gate: str) -> Path:
    from cvt.config import RESULTS_DIR, load_benchmark

    return RESULTS_DIR / load_benchmark()["benchmark_version"] / model.id / f"{gate}.json"


@app.command()
def doctor(
    probe_backends: Annotated[bool, typer.Option(
        "--probe-backends", help="Build probe environments and test rocm/cpu/directml (downloads GBs).")] = False,
    backend: Annotated[list[str] | None, typer.Option(
        "--backend", "-b", help="Probe only this backend (repeatable).")] = None,
    create_data_dir: Annotated[bool, typer.Option(
        "--create-data-dir", help="Create the CVT_DATA_DIR folder if it does not exist.")] = False,
) -> None:
    """Check the PC: versions, GPU, data folder, privacy hook, and (optionally) backends."""
    from cvt.doctor import print_summary, run_doctor, write_report

    report, blockers, _ = run_doctor(probe_backends or bool(backend), backend, create_data_dir)
    out = write_report(report)
    print_summary(report, out)
    raise typer.Exit(1 if blockers else 0)


@app.command("privacy-check")
def privacy_check(
    staged: Annotated[bool, typer.Option("--staged", help="Check files staged for commit.")] = False,
    files: Annotated[list[Path] | None, typer.Argument(help="Files to check.")] = None,
) -> None:
    """Refuse audio, weights, archives, files over 1 MB, and private paths."""
    from cvt.privacy import path_problems, staged_problems

    if not staged and not files:
        typer.echo("Nothing to check: pass --staged or file paths.", err=True)
        raise typer.Exit(2)
    problems = staged_problems() if staged else path_problems(files or [])
    if problems:
        typer.echo("Privacy check FAILED - commit blocked:", err=True)
        for p in problems:
            typer.echo(f"  - {p}", err=True)
        typer.echo("Move private data to CVT_DATA_DIR, or clean the text, then try again.", err=True)
        raise typer.Exit(1)
    typer.echo("Privacy check passed.")


def main() -> None:
    try:
        app()
    except KeyboardInterrupt:
        sys.exit(130)
