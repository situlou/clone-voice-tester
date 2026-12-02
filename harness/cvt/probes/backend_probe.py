"""Backend probe. Runs INSIDE a throwaway probe environment, not in the cvt env.

Usage: python backend_probe.py <kind> <expect>
  kind:   torch | onnx-dml
  expect: gpu | cpu
Prints one JSON object on the last line of stdout. Standard library + torch/onnxruntime only.
"""

import json
import math
import platform
import sys
import time


def probe_torch(expect: str) -> dict:
    import torch

    out = {
        "torch": torch.__version__,
        "hip": getattr(torch.version, "hip", None),
        "cuda": getattr(torch.version, "cuda", None),
        "gpu_visible": bool(torch.cuda.is_available()),
        "python": platform.python_version(),
    }
    if expect == "gpu":
        if not out["gpu_visible"]:
            out.update(ok=False, error="torch.cuda.is_available() is False: no GPU visible to this build")
            return out
        device = "cuda"  # ROCm builds expose AMD GPUs through the torch.cuda API
        props = torch.cuda.get_device_properties(0)
        out["device_name"] = torch.cuda.get_device_name(0)
        out["gfx_arch"] = getattr(props, "gcnArchName", None)
        out["vram_total_mb"] = round(props.total_memory / 2**20)
    else:
        device = "cpu"
        out["device_name"] = platform.processor() or "cpu"

    tests = {}
    for label, dtype in (("matmul_fp32", torch.float32), ("matmul_fp16", torch.float16),
                         ("matmul_bf16", torch.bfloat16)):
        try:
            a = torch.randn(1024, 1024, device=device, dtype=dtype)
            t0 = time.perf_counter()
            v = float((a @ a).float().sum().item())
            tests[label] = {"ok": math.isfinite(v), "seconds": round(time.perf_counter() - t0, 4)}
        except Exception as e:  # noqa: BLE001 - report every failure
            tests[label] = {"ok": False, "error": f"{type(e).__name__}: {e}"[:300]}
    try:
        x = torch.randn(1, 16, 16000, device=device)
        w = torch.randn(32, 16, 9, device=device)
        t0 = time.perf_counter()
        v = float(torch.nn.functional.conv1d(x, w).sum().item())
        tests["conv1d_fp32"] = {"ok": math.isfinite(v), "seconds": round(time.perf_counter() - t0, 4)}
    except Exception as e:  # noqa: BLE001
        tests["conv1d_fp32"] = {"ok": False, "error": f"{type(e).__name__}: {e}"[:300]}
    if device == "cuda":
        out["peak_alloc_mb"] = round(torch.cuda.max_memory_allocated() / 2**20, 1)
    out["tests"] = tests
    # fp32 matmul + conv1d are required; fp16/bf16 failures are reported but not fatal.
    out["ok"] = tests["matmul_fp32"]["ok"] and tests["conv1d_fp32"]["ok"]
    return out


def probe_onnx_dml() -> dict:
    import onnxruntime as ort

    providers = ort.get_available_providers()
    return {
        "onnxruntime": ort.__version__,
        "providers": providers,
        "python": platform.python_version(),
        "ok": "DmlExecutionProvider" in providers,
        "note": "provider availability only; no model is run",
    }


def main() -> None:
    kind, expect = sys.argv[1], sys.argv[2]
    try:
        result = probe_torch(expect) if kind == "torch" else probe_onnx_dml()
    except Exception as e:  # noqa: BLE001
        result = {"ok": False, "error": f"{type(e).__name__}: {e}"[:500]}
    print(json.dumps(result))


if __name__ == "__main__":
    main()
