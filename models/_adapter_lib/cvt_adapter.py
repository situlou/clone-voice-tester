"""Helper used by every models/<id>/adapter.py (design item 26). Standard library only.

It runs INSIDE the model's own environment. The runner puts this folder on PYTHONPATH.
An adapter supplies two functions and calls `main`:

    def load(job) -> model            # may return (model, "cuda:0") to report the device itself
    def synthesize(model, job, sentence, seed) -> (audio, sample_rate)
        # audio: float samples in [-1, 1] (numpy array, torch tensor or list)

    if __name__ == "__main__":
        cvt_adapter.main(load, synthesize)

Modes:
    adapter.py --job job.json        generate every sentence x seed, write WAVs + result.json
    adapter.py --prefetch job.json   load the model once (downloads weights while online), then exit
"""

from __future__ import annotations

import argparse
import atexit
import json
import os
import platform
import random
import sys
import time
import traceback
import wave
from pathlib import Path

CUDA_ONLY = ("flash_attn", "deepspeed", "triton", "vllm", "mamba_ssm", "xformers", "causal_conv1d")


class Job(dict):
    """job.json as a dict, with attribute access for the common fields."""

    def __getattr__(self, key):
        try:
            return self[key]
        except KeyError as e:
            raise AttributeError(key) from e


def read_job(path: str | Path) -> Job:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    for key in ("model_id", "backend", "seeds", "reference", "sentences", "output_dir", "settings"):
        if key not in data:
            raise ValueError(f"job.json is missing '{key}'")
    return Job(data)


class Progress:
    """Appends events (loaded, clip_done, error) that the runner reads to drive its timers."""

    def __init__(self, path: Path):
        self.path = path

    def event(self, kind: str, **fields) -> None:
        line = json.dumps({"t": time.time(), "event": kind, **fields}, ensure_ascii=False)
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(line + "\n")
            f.flush()


def set_seed(seed: int) -> None:
    random.seed(seed)
    try:
        import numpy as np

        np.random.seed(seed)
    except ImportError:
        pass
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def torch_device(backend: str) -> str:
    """The device string to ask for: ROCm PyTorch exposes the AMD GPU as 'cuda'."""
    if backend == "rocm":
        import torch

        if not torch.cuda.is_available():
            raise RuntimeError("ROCm backend requested but torch.cuda.is_available() is False")
        return "cuda"
    return "cpu"


def device_of(model) -> str:
    """Where the weights actually are: the first torch parameter found, else 'cpu'."""
    try:
        import torch
    except ImportError:
        return "cpu"
    seen: set[int] = set()
    stack = [model]
    while stack and len(seen) < 5000:
        obj = stack.pop()
        if id(obj) in seen:
            continue
        seen.add(id(obj))
        if isinstance(obj, torch.nn.Module):
            for p in obj.parameters():
                return str(p.device)
        if isinstance(obj, torch.Tensor):
            return str(obj.device)
        if isinstance(obj, dict):
            stack.extend(obj.values())
        elif isinstance(obj, (list, tuple)):
            stack.extend(obj)
        elif hasattr(obj, "__dict__"):
            stack.extend(v for v in vars(obj).values() if not isinstance(v, (str, bytes, int, float)))
    return "cpu"


def versions() -> dict:
    out = {"python": platform.python_version()}
    try:
        import torch

        out["torch"] = torch.__version__
        out["torch_hip"] = getattr(torch.version, "hip", None)
        out["torch_cuda"] = getattr(torch.version, "cuda", None)
    except ImportError:
        pass
    return out


def reason_for(exc: BaseException) -> str:
    text = f"{type(exc).__name__}: {exc}"
    if isinstance(exc, ImportError):
        for pkg in CUDA_ONLY:
            if pkg in text:
                return f"CUDA_ONLY_DEP:{pkg.replace('_', '-')}"
    low = text.lower()
    # AMD's ROCm PyTorch for Windows is built without torch.distributed; CPU builds have it.
    if "torch.distributed" in low or ("distributed" in low and "reduceop" in low):
        return "BACKEND_LIMIT:torch.distributed"
    if "out of memory" in low or type(exc).__name__ in ("OutOfMemoryError", "MemoryError"):
        return "OOM"
    if "cuda_home" in low or "nvcc" in low or "no cuda gpus" in low or "nvidia driver" in low:
        return "CUDA_ONLY_DEP:cuda"
    return "MODEL_ERROR"


def _pcm16(audio) -> tuple[bytes, int]:
    if hasattr(audio, "detach"):  # torch tensor
        audio = audio.detach().float().cpu().numpy()
    try:
        import numpy as np

        arr = np.asarray(audio, dtype=np.float32).reshape(-1)
        return (np.clip(arr, -1.0, 1.0) * 32767.0).astype("<i2").tobytes(), int(arr.size)
    except ImportError:
        import array

        vals = [max(-1.0, min(1.0, float(x))) for x in audio]
        return array.array("h", (int(v * 32767) for v in vals)).tobytes(), len(vals)


def write_wav(path: Path, audio, sample_rate: int) -> float:
    """Writes 16-bit mono PCM at the model's native rate; returns the length in seconds."""
    data, n = _pcm16(audio)
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(int(sample_rate))
        w.writeframes(data)
    return n / float(sample_rate)


def _excerpt(exc: BaseException) -> str:
    return "".join(traceback.format_exception(exc))[-3000:]


def _unpack(loaded):
    if isinstance(loaded, tuple) and len(loaded) == 2 and isinstance(loaded[1], str):
        return loaded
    return loaded, device_of(loaded)


def main(load, synthesize, argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--job")
    mode.add_argument("--prefetch")
    args = ap.parse_args(argv)
    job = read_job(args.job or args.prefetch)
    out = Path(job.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    progress = Progress(out / "progress.jsonl")
    result = {"status": "failed", "reason_code": None, "backend_requested": job.backend,
              "device_actual": None, "load_seconds": None, "sample_rate": None, "per_clip": [],
              "versions": {}, "error_excerpt": None}

    def finish(code: int) -> int:
        result["versions"] = versions()
        tmp = out / "result.json.tmp"
        tmp.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
        tmp.replace(out / "result.json")
        progress.event("done", status=result["status"])
        # ROCm/HIP on Windows can hang during interpreter shutdown. Everything is written, so leave
        # now instead of running finalizers (the runner also kills a process that lingers).
        # atexit handlers still run first: adapters use them to stop helper processes (fish-speech's
        # server), which os._exit would otherwise leave running with their memory.
        try:
            atexit._run_exitfuncs()
        except Exception:  # noqa: BLE001, S110 - cleanup must not block the exit
            pass
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(code)

    t0 = time.perf_counter()
    try:
        model, device = _unpack(load(job))
    except BaseException as e:  # noqa: BLE001 - every failure becomes a reason code
        result.update(reason_code=reason_for(e), error_excerpt=_excerpt(e))
        progress.event("error", stage="load", reason=result["reason_code"])
        return finish(1)
    result.update(load_seconds=round(time.perf_counter() - t0, 2), device_actual=device)
    progress.event("loaded", device=device, load_seconds=result["load_seconds"])
    if args.prefetch:
        result["status"] = "ok"
        return finish(0)

    for seed in job.seeds:
        for sentence in job.sentences:
            set_seed(seed)
            t = time.perf_counter()
            try:
                audio, sr = synthesize(model, job, sentence, seed)
                wav = out / f"{sentence['id']}_s{seed}.wav"
                seconds_audio = write_wav(wav, audio, sr)
            except BaseException as e:  # noqa: BLE001
                result.update(reason_code=reason_for(e), error_excerpt=_excerpt(e),
                              status="partial" if result["per_clip"] else "failed")
                progress.event("error", stage="synthesize", sentence_id=sentence["id"],
                               reason=result["reason_code"])
                return finish(1)
            result["sample_rate"] = int(sr)
            clip = {"sentence_id": sentence["id"], "seed": seed, "wav": wav.name,
                    "seconds_audio": round(seconds_audio, 3),
                    "seconds_compute": round(time.perf_counter() - t, 3)}
            result["per_clip"].append(clip)
            progress.event("clip_done", **clip)
    result["status"] = "ok"
    return finish(0)


if __name__ == "__main__":  # pragma: no cover
    sys.exit("Import cvt_adapter from a model's adapter.py.")
