"""`cvt setup`: one locked uv environment per model and backend (design item 15).

models/<id>/backends/<backend>/pyproject.toml (+ uv.lock) describe the environment. It is built
under CVT_DATA_DIR/envs/<id>-<backend> with `uv sync --frozen`. Then the adapter is run once in
`--prefetch` mode, online, so the model downloads its own weights into CVT_DATA_DIR/cache. Later
runs are offline (HF_HUB_OFFLINE=1). The downloaded Hugging Face revision is pinned in model.yaml.
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

from cvt.config import REPO_ROOT, DataPaths, child_env
from cvt.models import Model


@dataclass(frozen=True)
class SetupResult:
    ok: bool
    reason: str | None
    detail: str


def backend_dir(model: Model, backend: str) -> Path:
    return model.folder / "backends" / backend


def env_dir(paths: DataPaths, model: Model, backend: str) -> Path:
    return paths.envs / f"{model.id.lstrip('_')}-{backend}"


def env_python(env: Path) -> Path:
    return env / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")


def adapter_env(paths: DataPaths, offline: bool, backend: str | None = None,
                bench: dict | None = None) -> dict[str, str]:
    env = child_env(paths)
    lib = str(REPO_ROOT / "models" / "_adapter_lib")
    env["PYTHONPATH"] = lib + os.pathsep + env.get("PYTHONPATH", "") if env.get("PYTHONPATH") else lib
    env["HF_HUB_OFFLINE"] = "1" if offline else "0"
    env["PYTHONIOENCODING"] = "utf-8"
    # GPU kernel caches live with the other caches, so `cvt clean` and other PCs behave the same.
    env["MIOPEN_USER_DB_PATH"] = str(paths.cache / "miopen")
    env["MIOPEN_CUSTOM_CACHE_DIR"] = str(paths.cache / "miopen")
    if backend and bench:
        env.update({k: str(v) for k, v in (bench.get("backend_env") or {}).get(backend, {}).items()})
    return env


def _tail(text: str, n: int = 2500) -> str:
    return text[-n:] if text else ""


def build_env(paths: DataPaths, model: Model, backend: str, timeout_s: float) -> SetupResult:
    project = backend_dir(model, backend)
    if not (project / "pyproject.toml").is_file():
        return SetupResult(False, "INSTALL_FAILED", f"no {project.relative_to(REPO_ROOT)}/pyproject.toml")
    env = child_env(paths)
    env["UV_PROJECT_ENVIRONMENT"] = str(env_dir(paths, model, backend))
    frozen = ["--frozen"] if (project / "uv.lock").is_file() else []
    cmd = ["uv", "sync", "--project", str(project), *frozen]
    try:
        p = subprocess.run(cmd, env=env, capture_output=True, text=True, encoding="utf-8",
                           errors="replace", timeout=timeout_s, check=False)
    except subprocess.TimeoutExpired:
        return SetupResult(False, "TIMEBOX_EXCEEDED", "environment build hit the setup limit")
    if p.returncode != 0:
        out = p.stderr + p.stdout
        m = re.search(r"\b(flash[-_]attn|deepspeed|triton|vllm|mamba[-_]ssm|xformers)\b", out, re.IGNORECASE)
        reason = f"CUDA_ONLY_DEP:{m.group(1).lower().replace('_', '-')}" if m else "INSTALL_FAILED"
        return SetupResult(False, reason, _tail(out))
    return SetupResult(True, None, _tail(p.stdout + p.stderr, 800))


def hf_revision(paths: DataPaths, hf_id: str | None) -> str | None:
    """The commit the model downloaded, from the HF cache's refs/main."""
    if not hf_id:
        return None
    ref = paths.cache / "hf" / "hub" / f"models--{hf_id.replace('/', '--')}" / "refs" / "main"
    return ref.read_text(encoding="utf-8").strip() if ref.is_file() else None


def pin_revision(model: Model, revision: str) -> bool:
    """Writes the downloaded revision into model.yaml if it was still null."""
    if model.spec["weights"].get("revision"):
        return False
    file = model.folder / "model.yaml"
    text = file.read_text(encoding="utf-8")
    new, n = re.subn(r"(weights:.*?\n(?:\s+.*\n)*?\s+revision: )null", rf"\g<1>{revision}", text, count=1)
    if n == 0:
        new, n = re.subn(r"(weights: \{.*?revision: )null", rf"\g<1>{revision}", text, count=1)
    if n:
        file.write_text(new, encoding="utf-8", newline="\n")
    return bool(n)
