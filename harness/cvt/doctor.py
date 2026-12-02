"""`cvt doctor`: check the PC before anything else (CUJ 1, build step 1).

Without --probe-backends it only inspects the system (fast, no downloads).
With --probe-backends it builds a throwaway uv environment per backend under
<data folder>/envs/_probe-<name> (several GB for ROCm) and runs a small maths test.
"""

from __future__ import annotations

import json
import platform
import shutil
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

from cvt import __version__
from cvt.config import (
    REPO_ROOT,
    RESULTS_DIR,
    ConfigError,
    DataPaths,
    child_env,
    data_dir,
    load_benchmark,
)
from cvt.install_tools import tool_env
from cvt.logs import log_event
from cvt.privacy import clean_text

PROBE_SCRIPT = Path(__file__).parent / "probes" / "backend_probe.py"


def _run(cmd: list[str], timeout: float = 30, **kw) -> subprocess.CompletedProcess | None:
    try:
        return subprocess.run(cmd, check=False, capture_output=True, text=True, timeout=timeout,
                              encoding="utf-8", errors="replace", **kw)
    except (OSError, subprocess.TimeoutExpired):
        return None


def tool_version(exe: str, args: tuple[str, ...] = ("--version",)) -> str | None:
    """Version line of a program, looking in the project's tools/ first, then PATH."""
    env = tool_env()
    found = shutil.which(exe, path=env.get("PATH"))
    if not found:
        return None
    r = _run([found, *args], env=env)
    if r is None:
        return None
    text = (r.stdout or r.stderr).strip().splitlines()
    return text[0].strip() if text else "unknown"


def _reg(path: str, name: str):
    try:
        import winreg

        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, path) as k:
            return winreg.QueryValueEx(k, name)[0]
    except OSError:
        return None


def gpus() -> list[dict]:
    """GPU names, drivers and VRAM (from the display-adapter registry keys)."""
    out: list[dict] = []
    try:
        import winreg

        base = r"SYSTEM\ControlSet001\Control\Class\{4d36e968-e325-11ce-bfc1-08002be10318}"
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, base) as root:
            i = 0
            while True:
                try:
                    sub = winreg.EnumKey(root, i)
                except OSError:
                    break
                i += 1
                if not sub.isdigit():
                    continue
                try:
                    with winreg.OpenKey(root, sub) as k:
                        def q(n, _k=k):
                            try:
                                return winreg.QueryValueEx(_k, n)[0]
                            except OSError:
                                return None
                        desc = q("DriverDesc")
                        if not desc:
                            continue
                        mem = q("HardwareInformation.qwMemorySize")
                        out.append({
                            "name": desc,
                            "driver": q("DriverVersion"),
                            "vram_gb": round(int(mem) / 2**30, 1) if mem else None,
                        })
                except OSError:
                    continue
    except ImportError:
        pass
    # Basic Microsoft display adapters and duplicates are noise.
    seen, uniq = set(), []
    for g in out:
        key = (g["name"], g["driver"])
        if key not in seen and "Microsoft Basic" not in g["name"]:
            seen.add(key)
            uniq.append(g)
    return uniq


def git_state(repo: Path) -> dict:
    if not shutil.which("git"):
        return {"repo": False, "hooks_path": None, "note": "git not installed"}
    r = _run(["git", "rev-parse", "--is-inside-work-tree"], cwd=repo)
    if r is None or r.returncode != 0:
        return {"repo": False, "hooks_path": None, "note": "not a git repository yet (run: git init)"}
    hp = _run(["git", "config", "--get", "core.hooksPath"], cwd=repo)
    hooks = hp.stdout.strip() if hp and hp.returncode == 0 else None
    changed = False
    if hooks != ".githooks":
        _run(["git", "config", "core.hooksPath", ".githooks"], cwd=repo)
        hooks, changed = ".githooks", True
    return {"repo": True, "hooks_path": hooks, "hook_enabled_now": changed}


def probe_backend(name: str, spec: dict, paths: DataPaths) -> dict:
    """Build envs/_probe-<name> with uv and run the probe script inside it."""
    env_dir = paths.envs / f"_probe-{name}"
    py = env_dir / "Scripts" / "python.exe"
    env = child_env(paths)
    started = datetime.now(UTC)
    result: dict = {"backend": name, "index": spec.get("index")}
    if not py.exists():
        r = _run(["uv", "venv", "--python", spec["python"], str(env_dir)], timeout=600, env=env)
        if r is None or r.returncode != 0:
            result.update(ok=False, stage="venv", error=_tail(r))
            return result
    cmd = ["uv", "pip", "install", "--python", str(py)]
    if spec.get("index"):
        cmd += ["--index", spec["index"]]
    cmd += spec["packages"]
    r = _run(cmd, timeout=60 * 60, env=env)
    if r is None or r.returncode != 0:
        result.update(ok=False, stage="install", error=_tail(r))
        return result
    r = _run([str(py), str(PROBE_SCRIPT), spec["kind"], spec["expect"]], timeout=600, env=env)
    if r is None:
        result.update(ok=False, stage="probe", error="probe timed out or could not start")
        return result
    try:
        result.update(json.loads(r.stdout.strip().splitlines()[-1]))
    except (json.JSONDecodeError, IndexError):
        result.update(ok=False, stage="probe", error=_tail(r))
    result["seconds"] = round((datetime.now(UTC) - started).total_seconds(), 1)
    return result


def _tail(r: subprocess.CompletedProcess | None, n: int = 12) -> str:
    if r is None:
        return "command timed out or could not start"
    lines = ((r.stderr or "") + "\n" + (r.stdout or "")).strip().splitlines()
    return "\n".join(lines[-n:])


def run_doctor(probe_backends: bool, only: list[str] | None, create_data_dir: bool) -> tuple[dict, list[str], list[str]]:
    """Return (report, blockers, warnings)."""
    blockers: list[str] = []
    warnings: list[str] = []
    bench = load_benchmark()

    report: dict = {
        "schema_version": 1,
        "cvt_version": __version__,
        "benchmark_version": bench["benchmark_version"],
        "checked": datetime.now(UTC).isoformat(timespec="seconds"),
        "windows": {"release": platform.release(), "version": platform.version()},
        "cpu": platform.processor(),
        "python_cvt": platform.python_version(),
        "gpus": gpus(),
        "tools": {
            "uv": tool_version("uv"),
            "git": tool_version("git"),
            "ffmpeg": tool_version("ffmpeg", ("-version",)),
            "espeak-ng": tool_version("espeak-ng"),
        },
    }

    lp = _reg(r"SYSTEM\CurrentControlSet\Control\FileSystem", "LongPathsEnabled")
    dm = _reg(r"SOFTWARE\Microsoft\Windows\CurrentVersion\AppModelUnlock",
              "AllowDevelopmentWithoutDevLicense")
    report["windows"]["long_paths"] = lp == 1
    report["windows"]["developer_mode"] = dm == 1
    if lp != 1:
        warnings.append("Windows long paths are off (needed by some model installs). "
                        "See docs/SETUP_WINDOWS.md.")
    if dm != 1:
        warnings.append("Developer Mode is off (Hugging Face cache symlinks will fall back to copies).")
    for tool in ("uv", "git"):
        if not report["tools"][tool]:
            blockers.append(f"{tool} is not installed.")
    if not report["tools"]["ffmpeg"]:
        warnings.append("ffmpeg is not installed (needed for audio handling).")
    if not report["tools"]["espeak-ng"]:
        warnings.append("espeak-ng is missing (some models need it for phonemes). "
                        "Run: uv run --project harness cvt install-tools")
    if not any("AMD" in g["name"] or "Radeon" in g["name"] for g in report["gpus"]):
        warnings.append("No AMD Radeon GPU found in the display adapters.")

    paths: DataPaths | None = None
    try:
        root = data_dir(create=create_data_dir)
        paths = DataPaths(root)
        free_gb = round(shutil.disk_usage(root).free / 2**30)
        report["data_dir"] = {"ok": True, "has_spaces": " " in str(root), "free_gb": free_gb}
        if " " in str(root):
            warnings.append("The data folder path contains spaces; some build scripts break on them.")
        if free_gb < 300:
            warnings.append(f"Only {free_gb} GB free on the data folder drive; plan for 300–500 GB.")
    except ConfigError as e:
        report["data_dir"] = {"ok": False, "error": str(e)}
        blockers.append(str(e))

    report["git"] = git_state(REPO_ROOT)
    if not report["git"]["repo"]:
        warnings.append("Not a git repository yet, so the privacy hook is not active (run: git init).")

    backends: dict = {}
    if probe_backends and paths is not None:
        for name, spec in bench.get("probes", {}).items():
            if only and name not in only:
                continue
            print(f"  probing backend '{name}' (first run downloads packages; ROCm is several GB)...",
                  flush=True)
            res = probe_backend(name, spec, paths)
            backends[name] = res
            log_event(paths.logs, "doctor", "probe", "ok" if res.get("ok") else "failed",
                      backend=name, detail=res)
        if not any(b.get("ok") for b in backends.values()):
            blockers.append("No backend works. Stop here: nothing can run (design build step 1).")
    report["backends"] = backends or None
    report["blockers"] = blockers
    report["warnings"] = warnings
    return report, blockers, warnings


def write_report(report: dict, results_dir: Path = RESULTS_DIR) -> Path:
    out = results_dir / "system" / "doctor.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    # Merge: keep earlier backend results for backends not probed this time.
    if out.exists() and report.get("backends") is not None:
        try:
            old = json.loads(out.read_text(encoding="utf-8")).get("backends") or {}
            report["backends"] = {**old, **report["backends"]}
        except json.JSONDecodeError:
            pass
    elif out.exists() and report.get("backends") is None:
        try:
            report["backends"] = json.loads(out.read_text(encoding="utf-8")).get("backends")
            report["backends_note"] = "from an earlier --probe-backends run"
        except json.JSONDecodeError:
            pass
    out.write_text(clean_text(json.dumps(report, indent=2, ensure_ascii=False)) + "\n",
                   encoding="utf-8")
    return out


def print_summary(report: dict, out: Path) -> None:
    w = sys.stdout.write
    w(f"\nclone-voice-tester doctor  (benchmark {report['benchmark_version']})\n")
    w(f"  Windows {report['windows']['release']} build {report['windows']['version']}\n")
    for g in report["gpus"]:
        w(f"  GPU: {g['name']}  driver {g['driver']}  VRAM {g['vram_gb']} GB\n")
    for k, v in report["tools"].items():
        w(f"  {k:<10} {v or 'MISSING'}\n")
    dd = report["data_dir"]
    w(f"  data dir   {'ok, ' + str(dd['free_gb']) + ' GB free' if dd['ok'] else 'NOT OK'}\n")
    w(f"  git hook   {report['git'].get('hooks_path') or 'not active'}\n")
    if report.get("backends"):
        w("  backends:\n")
        for name, b in report["backends"].items():
            state = "PASS" if b.get("ok") else "FAIL"
            detail = b.get("device_name") or b.get("error", "")
            extra = f" ({b['gfx_arch']})" if b.get("gfx_arch") else ""
            w(f"    {name:<9} {state}  {str(detail).splitlines()[0] if detail else ''}{extra}\n")
    else:
        w("  backends:  not probed (run: cvt doctor --probe-backends)\n")
    for msg in report["warnings"]:
        w(f"  WARNING: {msg}\n")
    for msg in report["blockers"]:
        w(f"  BLOCKER: {msg}\n")
    w(f"  report written to {out.relative_to(REPO_ROOT).as_posix()}\n")
