"""Paths and settings.

Private data (recordings, generated audio, environments, caches, ratings,
checkpoints, logs) lives in the data folder, which must be outside the repo.

Where the data folder is, in order of priority:
  1. the CVT_DATA_DIR environment variable (handy for one-off runs and tests)
  2. `data_dir:` in cvt.local.yaml at the repo root (per computer, never committed;
     written by `cvt init --data-dir <path>`)
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
BENCHMARK_FILE = REPO_ROOT / "eval" / "benchmark.yaml"
RESULTS_DIR = REPO_ROOT / "results"
LOCAL_CONFIG = REPO_ROOT / "cvt.local.yaml"
ENV_VAR = "CVT_DATA_DIR"
INIT_HINT = 'Run once on this computer:  uv run --project harness cvt init --data-dir "F:\\cvt"'


class ConfigError(Exception):
    """A configuration problem the user must fix; message says how."""


def _norm(p: Path) -> str:
    return os.path.normcase(os.path.abspath(p))


def is_inside(child: Path, parent: Path) -> bool:
    c, p = _norm(child), _norm(parent)
    return c == p or c.startswith(p.rstrip("\\/") + os.sep)


def read_local_config(local_file: Path = LOCAL_CONFIG) -> dict:
    if not local_file.exists():
        return {}
    with open(local_file, encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    if not isinstance(data, dict):
        raise ConfigError(f"{local_file.name} must be a YAML mapping, e.g.  data_dir: F:\\cvt")
    return data


def configured_data_dir(local_file: Path = LOCAL_CONFIG) -> tuple[str, str] | None:
    """(raw value, source) of the configured data folder, or None. Never raises."""
    raw = os.environ.get(ENV_VAR, "").strip()
    if raw:
        return raw, f"environment variable {ENV_VAR}"
    try:
        value = str(read_local_config(local_file).get("data_dir") or "").strip()
    except (ConfigError, yaml.YAMLError, OSError):
        return None
    return (value, local_file.name) if value else None


def check_data_dir(raw: str, source: str, create: bool = False,
                   repo_root: Path = REPO_ROOT) -> Path:
    """Validate a data-folder path. Raises ConfigError with a fix-it message."""
    path = Path(raw).expanduser()
    if not path.is_absolute():
        raise ConfigError(f"The data folder must be an absolute path, got {raw!r} ({source}).")
    if is_inside(path, repo_root) or is_inside(repo_root, path):
        raise ConfigError(
            f"The data folder ({path}, from {source}) overlaps the repository ({repo_root}). "
            "Private voice data must live outside the repo."
        )
    if not path.exists():
        if not create:
            raise ConfigError(f"The data folder does not exist: {path} (from {source}).\n{INIT_HINT}")
        path.mkdir(parents=True)
    return path


def data_dir(create: bool = False, repo_root: Path = REPO_ROOT,
             local_file: Path = LOCAL_CONFIG) -> Path:
    """Return the checked data folder. Raises ConfigError with a fix-it message."""
    found = configured_data_dir(local_file)
    if not found:
        raise ConfigError(
            "The private data folder is not set. Choose a folder outside the repo, with no "
            f"spaces, on a drive with 300-500 GB free.\n{INIT_HINT}"
        )
    return check_data_dir(*found, create=create, repo_root=repo_root)


def write_local_config(data_dir_value: Path, local_file: Path = LOCAL_CONFIG) -> None:
    data = read_local_config(local_file)
    data["data_dir"] = str(data_dir_value)
    header = ("# Settings for THIS computer only. Never committed (listed in .gitignore).\n"
              "# Copy cvt.local.example.yaml or run `cvt init --data-dir <path>`.\n")
    local_file.write_text(header + yaml.safe_dump(data, allow_unicode=True), encoding="utf-8")


@dataclass(frozen=True)
class DataPaths:
    root: Path

    @property
    def recordings(self) -> Path:
        return self.root / "data" / "recordings"

    @property
    def envs(self) -> Path:
        return self.root / "envs"

    @property
    def cache(self) -> Path:
        return self.root / "cache"

    @property
    def artifacts(self) -> Path:
        return self.root / "artifacts"

    @property
    def ratings(self) -> Path:
        return self.root / "ratings"

    @property
    def checkpoints(self) -> Path:
        return self.root / "checkpoints"

    @property
    def logs(self) -> Path:
        return self.root / "logs"


def child_env(paths: DataPaths) -> dict[str, str]:
    """Environment for child processes: caches under the data folder, plus project tools
    (tools/ from `cvt install-tools`) on PATH with their variables."""
    from cvt.install_tools import tool_env  # local import: install_tools imports config

    env = tool_env()
    env["HF_HOME"] = str(paths.cache / "hf")
    env["TORCH_HOME"] = str(paths.cache / "torch")
    env["TTS_HOME"] = str(paths.cache / "tts")  # coqui-tts (XTTS-v2) model downloads
    env["UV_CACHE_DIR"] = str(paths.cache / "uv")
    env["PYTHONUTF8"] = "1"
    return env


def load_benchmark(path: Path = BENCHMARK_FILE) -> dict:
    with open(path, encoding="utf-8") as f:
        data = yaml.safe_load(f)
    if not isinstance(data, dict) or "benchmark_version" not in data:
        raise ConfigError(f"{path} is missing benchmark_version")
    return data
