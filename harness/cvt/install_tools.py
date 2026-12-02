"""`cvt install-tools`: install external programs inside the project (like npm install).

Each tool in tools.yaml is downloaded, checked against its sha256, unpacked into
tools/<name>/ (git-ignored), and checked by running it. Nothing is installed
into Windows, and no administrator rights are needed.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import urllib.request
from pathlib import Path

import yaml

from cvt.config import REPO_ROOT

TOOLS_FILE = REPO_ROOT / "tools.yaml"
TOOLS_DIR = REPO_ROOT / "tools"
MARKER = ".cvt-installed.json"


class ToolError(Exception):
    pass


def load_tools(path: Path = TOOLS_FILE) -> dict[str, dict]:
    if not path.exists():
        return {}
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def tool_dir(name: str, tools_dir: Path = TOOLS_DIR) -> Path:
    return tools_dir / name


def installed_version(name: str, tools_dir: Path = TOOLS_DIR) -> str | None:
    marker = tool_dir(name, tools_dir) / MARKER
    if not marker.exists():
        return None
    try:
        return json.loads(marker.read_text(encoding="utf-8")).get("version")
    except json.JSONDecodeError:
        return None


def tool_env(tools: dict[str, dict] | None = None, tools_dir: Path = TOOLS_DIR,
             base: dict[str, str] | None = None) -> dict[str, str]:
    """Environment additions for installed tools: PATH entries plus each tool's variables."""
    tools = load_tools() if tools is None else tools
    env = dict(base if base is not None else os.environ)
    path_entries: list[str] = []
    for name, spec in tools.items():
        d = tool_dir(name, tools_dir)
        if not (d / MARKER).exists():
            continue
        path_entries.append(str(d / spec.get("path", "")) if spec.get("path") else str(d))
        for key, value in (spec.get("env") or {}).items():
            env[key] = str(value).replace("{dir}", str(d))
    if path_entries:
        env["PATH"] = os.pathsep.join([*path_entries, env.get("PATH", "")])
    return env


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest().upper()


def _download(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(url, headers={"User-Agent": "cvt-install-tools"})
    with urllib.request.urlopen(req, timeout=120) as r, open(dest, "wb") as f:
        shutil.copyfileobj(r, f)


def _unpack_msi(msi: Path, spec: dict, target: Path, work: Path) -> None:
    extract = work / "extract"
    shutil.rmtree(extract, ignore_errors=True)
    extract.mkdir(parents=True)
    r = subprocess.run(
        ["msiexec.exe", "/a", str(msi), "/qn", f"TARGETDIR={extract}"],
        check=False, capture_output=True, text=True, timeout=600,
    )
    src = extract / spec.get("msi_subdir", "")
    if r.returncode != 0 or not src.is_dir():
        raise ToolError(f"msiexec could not unpack {msi.name} (exit {r.returncode})")
    shutil.rmtree(target, ignore_errors=True)
    shutil.move(str(src), str(target))  # also drops the space in "eSpeak NG"
    shutil.rmtree(extract, ignore_errors=True)


def _unpack_archive(archive: Path, spec: dict, target: Path, work: Path) -> None:
    """.zip / .7z / .tar.*: Windows' own bsdtar (libarchive) reads them all."""
    extract = work / "extract"
    shutil.rmtree(extract, ignore_errors=True)
    extract.mkdir(parents=True)
    tar = Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32" / "tar.exe"
    r = subprocess.run([str(tar) if tar.exists() else "tar", "-xf", str(archive), "-C", str(extract)],
                       check=False, capture_output=True, text=True, timeout=1200)
    src = extract / spec.get("subdir", "")
    if r.returncode != 0 or not src.is_dir():
        raise ToolError(f"could not unpack {archive.name} (tar exit {r.returncode}: {r.stderr.strip()[:200]})")
    shutil.rmtree(target, ignore_errors=True)
    shutil.move(str(src), str(target))
    shutil.rmtree(extract, ignore_errors=True)


def install_tool(name: str, spec: dict, tools_dir: Path = TOOLS_DIR, force: bool = False,
                 downloader=_download) -> str:
    """Install one tool. Returns a short status line."""
    target = tool_dir(name, tools_dir)
    if not force and installed_version(name, tools_dir) == spec["version"]:
        return f"{name} {spec['version']}: already installed"
    work = tools_dir / "_downloads"
    archive = work / Path(spec["url"]).name
    if not archive.exists() or sha256_of(archive) != spec["sha256"].upper():
        downloader(spec["url"], archive)
    got = sha256_of(archive)
    if got != spec["sha256"].upper():
        archive.unlink(missing_ok=True)
        raise ToolError(f"{name}: checksum mismatch (expected {spec['sha256']}, got {got}). "
                        "The download was deleted and nothing was installed.")
    if spec["kind"] == "msi":
        _unpack_msi(archive, spec, target, work)
    elif spec["kind"] == "archive":
        _unpack_archive(archive, spec, target, work)
    else:
        raise ToolError(f"{name}: unknown kind {spec['kind']!r}")

    exe, *args = spec["check"]
    # Marker first so tool_env applies the tool's variables to the check run.
    (target / MARKER).write_text(json.dumps({"version": spec["version"], "sha256": got}),
                                 encoding="utf-8")
    env = tool_env({name: spec}, tools_dir)
    r = subprocess.run([str(target / exe), *args], check=False, capture_output=True, text=True,
                       timeout=60, env=env)
    if r.returncode != 0:
        (target / MARKER).unlink(missing_ok=True)
        raise ToolError(f"{name}: installed files do not run ({exe} exit {r.returncode}).")
    first = (r.stdout or r.stderr).strip().splitlines()
    return f"{name} {spec['version']}: installed in tools/{name} ({first[0] if first else 'ok'})"


def install_all(only: list[str] | None = None, force: bool = False) -> list[str]:
    tools = load_tools()
    unknown = set(only or []) - set(tools)
    if unknown:
        raise ToolError(f"Unknown tool(s): {', '.join(sorted(unknown))}. Known: {', '.join(tools)}")
    return [install_tool(n, s, force=force) for n, s in tools.items() if not only or n in only]
