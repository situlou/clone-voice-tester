"""Fish Audio S2 Pro adapter through upstream's documented local API server (tools/api_server.py).

Upstream installs with `pip install -e .` from a clone. The environment holds the dependencies of
the pinned commit; this adapter clones that same commit into the private cache and runs, from it:
    python -m tools.api_server --llama-checkpoint-path <s2-pro> --decoder-checkpoint-path <codec.pth>
then sends each sentence to POST /v1/tts with the reference audio and its transcript, the request
that tools/api_client.py documents (msgpack ServeTTSRequest).
"""

import atexit
import io
import os
import socket
import subprocess
import sys
import time
from pathlib import Path

import cvt_adapter

COMMIT = "0f8a12e8a651062fdee9c33a894bdccd3a8513f1"
REPO = "https://github.com/fishaudio/fish-speech"
WEIGHTS = "fishaudio/s2-pro"


def _checkout() -> Path:
    root = Path(os.environ["CVT_CACHE_DIR"]) / "src" / f"fish-speech-{COMMIT[:12]}"
    if not (root / "tools" / "api_server.py").exists():
        root.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "clone", "--quiet", REPO, str(root)], check=True)
        subprocess.run(["git", "-C", str(root), "checkout", "--quiet", COMMIT], check=True)
    return root


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _stop(proc) -> None:
    if proc.poll() is None:
        if sys.platform == "win32":
            subprocess.run(["taskkill", "/T", "/F", "/PID", str(proc.pid)], capture_output=True, check=False)
        else:
            proc.kill()


def load(job):
    import requests
    from huggingface_hub import snapshot_download

    cvt_adapter.torch_device(job.backend)  # fails early if ROCm was asked for but is missing
    src = _checkout()
    ckpt = Path(snapshot_download(WEIGHTS))
    port = _free_port()
    work = Path(job.output_dir) / "_fish"
    work.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, PYTHONPATH=str(src) + os.pathsep + os.environ.get("PYTHONPATH", ""))
    if job.backend == "cpu":
        env["CUDA_VISIBLE_DEVICES"] = ""  # the server picks cuda whenever torch sees a GPU
    log = open(work / "server.log", "w", encoding="utf-8", errors="replace")  # noqa: SIM115
    proc = subprocess.Popen(
        [sys.executable, "-m", "tools.api_server", "--llama-checkpoint-path", str(ckpt),
         "--decoder-checkpoint-path", str(ckpt / "codec.pth"), "--listen", f"127.0.0.1:{port}"],
        cwd=str(src), env=env, stdout=log, stderr=subprocess.STDOUT)
    atexit.register(_stop, proc)
    url = f"http://127.0.0.1:{port}"
    while True:
        if proc.poll() is not None:
            tail = (work / "server.log").read_text(encoding="utf-8", errors="replace")[-2000:]
            raise RuntimeError(f"fish-speech api_server exited ({proc.returncode}):\n{tail}")
        try:
            if requests.get(f"{url}/v1/health", timeout=2).ok:
                break
        except requests.RequestException:
            pass
        time.sleep(2)
    ref_audio = Path(job.reference["wav"]).read_bytes()
    device = "cuda:0" if job.backend == "rocm" else "cpu"
    return {"url": url, "ref_audio": ref_audio, "proc": proc}, device


def synthesize(state, job, sentence, seed):
    import ormsgpack
    import requests
    import soundfile as sf

    body = {
        "text": sentence["text"],
        "references": [{"audio": state["ref_audio"], "text": job.reference["transcript"]}],
        "format": "wav",
        "seed": seed,
        "use_memory_cache": "on",
    }
    r = requests.post(f"{state['url']}/v1/tts", params={"format": "msgpack"}, data=ormsgpack.packb(body),
                      headers={"content-type": "application/msgpack"}, timeout=job.timeout_per_sentence_s)
    if r.status_code != 200:
        raise RuntimeError(f"fish-speech /v1/tts returned {r.status_code}: {r.text[:500]}")
    audio, sr = sf.read(io.BytesIO(r.content), dtype="float32")
    return audio, sr


if __name__ == "__main__":
    raise SystemExit(cvt_adapter.main(load, synthesize))
