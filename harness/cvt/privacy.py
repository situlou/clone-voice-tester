"""Privacy guard.

- clean_text(): replace private paths/usernames before writing committed files.
- check_blob(): decide whether one file may be committed.
- staged_problems(): run check_blob on every staged file (used by the git hook).
"""

from __future__ import annotations

import json
import os
import re
import subprocess
from pathlib import Path

from cvt.config import REPO_ROOT, configured_data_dir

BLOCKED_EXTENSIONS = {
    # audio
    ".wav", ".flac", ".mp3", ".ogg", ".m4a", ".opus", ".aac", ".webm",
    # weights / embeddings / arrays
    ".pt", ".pth", ".ckpt", ".safetensors", ".bin", ".onnx", ".npy", ".npz", ".pkl",
    # archives
    ".zip", ".tar", ".gz", ".7z", ".rar",
}
MAX_BYTES = 1_000_000
FORBIDDEN_RESULT_KEYS = {"wav", "path", "embedding", "embeddings", "transcript"}


def private_values() -> dict[str, str]:
    """Strings that must never appear in committed files, mapped to placeholders.

    Longest first, so a data dir under the home folder is replaced as <DATA>.
    """
    values: dict[str, str] = {}
    found = configured_data_dir()
    if found:
        values[str(Path(found[0]))] = "<DATA>"
    values[str(REPO_ROOT)] = "<REPO>"
    home = Path.home()
    values[str(home)] = "<HOME>"
    user = os.environ.get("USERNAME") or home.name
    if user and len(user) >= 3:
        values[user] = "<USER>"
    return dict(sorted(values.items(), key=lambda kv: -len(kv[0])))


def blocking_values() -> dict[str, str]:
    """The subset that blocks a commit: things that identify the person.

    The data dir and repo paths are replaced by clean_text() for portability, but
    they are not secret on their own (e.g. the documented default E:\\cvt). If one
    of them sits under the home folder, the home check catches it anyway.
    """
    return {k: v for k, v in private_values().items() if v in ("<HOME>", "<USER>")}


def _variants(value: str) -> list[str]:
    """A path as it may appear in text: backslashes, forward slashes, JSON-escaped."""
    out = {value, value.replace("\\", "/"), value.replace("\\", "\\\\")}
    return [v for v in out if v]


def clean_text(text: str, values: dict[str, str] | None = None) -> str:
    values = private_values() if values is None else values
    for raw, placeholder in values.items():
        for v in sorted(_variants(raw), key=len, reverse=True):
            text = re.sub(re.escape(v), placeholder, text, flags=re.IGNORECASE)
    return text


def _find_keys(obj, keys: set[str]) -> set[str]:
    found: set[str] = set()
    if isinstance(obj, dict):
        for k, v in obj.items():
            if str(k).lower() in keys:
                found.add(str(k))
            found |= _find_keys(v, keys)
    elif isinstance(obj, list):
        for v in obj:
            found |= _find_keys(v, keys)
    return found


def check_blob(name: str, data: bytes, values: dict[str, str] | None = None) -> list[str]:
    """Return the reasons this file must not be committed (empty list = allowed)."""
    values = blocking_values() if values is None else values
    problems: list[str] = []
    posix_name = name.replace("\\", "/")
    suffixes = {s.lower() for s in Path(posix_name).suffixes}
    blocked = suffixes & BLOCKED_EXTENSIONS
    if blocked:
        problems.append(f"{name}: blocked file type {sorted(blocked)} (voice data / weights / archives)")
    if len(data) > MAX_BYTES:
        problems.append(f"{name}: {len(data):,} bytes is over the {MAX_BYTES:,}-byte limit")
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError:
        if not blocked:
            problems.append(f"{name}: binary file (only text files may be committed)")
        return problems
    low = text.lower()
    for raw, placeholder in values.items():
        if any(v.lower() in low for v in _variants(raw)):
            problems.append(f"{name}: contains a private value (would be {placeholder})")
    if posix_name.startswith("results/") and posix_name.endswith(".json"):
        try:
            bad = _find_keys(json.loads(text), FORBIDDEN_RESULT_KEYS)
        except json.JSONDecodeError:
            problems.append(f"{name}: invalid JSON under results/")
        else:
            if bad:
                problems.append(f"{name}: results must hold scores only; found keys {sorted(bad)}")
    return problems


def _git(args: list[str], repo: Path) -> bytes:
    return subprocess.run(
        ["git", *args], cwd=repo, check=True, capture_output=True
    ).stdout


def staged_problems(repo: Path = REPO_ROOT) -> list[str]:
    names = _git(["diff", "--cached", "--name-only", "--diff-filter=ACMR", "-z"], repo)
    problems: list[str] = []
    for name in filter(None, names.decode("utf-8").split("\0")):
        data = _git(["show", f":{name}"], repo)  # the staged content, not the working copy
        problems += check_blob(name, data)
    return problems


def path_problems(paths: list[Path], repo: Path = REPO_ROOT) -> list[str]:
    problems: list[str] = []
    for p in paths:
        try:
            name = p.resolve().relative_to(repo).as_posix()
        except ValueError:
            name = str(p)
        problems += check_blob(name, p.read_bytes())
    return problems
