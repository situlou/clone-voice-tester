"""cvt command line.

Available: init, install-tools, doctor, privacy-check, record, desk. The other
commands in the design (setup, smoke, run, score, rate, reveal, report, variants,
ft-smoke, finetune, clean) arrive in later build steps.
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
