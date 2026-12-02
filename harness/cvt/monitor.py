"""Peak VRAM and RAM of a child process tree, measured from outside the model (design item 17).

VRAM: the Windows counter "GPU Process Memory(pid_<PID>_*)\\Dedicated Usage", read through PDH.
It works the same for ROCm, DirectML and anything else using the GPU. RAM: psutil RSS of the tree.
A value that cannot be read stays None. It is never guessed.
"""

from __future__ import annotations

import threading
import time

import psutil


def _tree(pid: int) -> list[psutil.Process]:
    try:
        root = psutil.Process(pid)
        return [root, *root.children(recursive=True)]
    except psutil.Error:
        return []


def _rss_mb(procs: list[psutil.Process]) -> float | None:
    total = 0
    for p in procs:
        try:
            total += p.memory_info().rss
        except psutil.Error:
            continue
    return total / 2**20 if total else None


def _vram_mb(pids: list[int]) -> float | None:
    try:
        import win32pdh
    except ImportError:
        return None
    total = 0.0
    found = False
    for pid in pids:
        try:
            paths = win32pdh.ExpandCounterPath(rf"\GPU Process Memory(pid_{pid}_*)\Dedicated Usage")
        except Exception:  # noqa: BLE001, S112 - counter missing or process gone
            continue
        for path in paths:
            try:
                q = win32pdh.OpenQuery()
                h = win32pdh.AddCounter(q, path)
                win32pdh.CollectQueryData(q)
                _, value = win32pdh.GetFormattedCounterValue(h, win32pdh.PDH_FMT_LARGE)
                win32pdh.CloseQuery(q)
            except Exception:  # noqa: BLE001, S112 - process ended mid-read
                continue
            total += value
            found = True
    return total / 2**20 if found else None


class Monitor:
    """Polls in a background thread until stop(); keeps the peaks."""

    def __init__(self, pid: int, interval: float = 0.25):
        self.pid = pid
        self.interval = interval
        self.peak_ram_mb: float | None = None
        self.peak_vram_mb: float | None = None
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, daemon=True)

    def start(self) -> Monitor:
        self._thread.start()
        return self

    def _loop(self) -> None:
        while not self._stop.is_set():
            procs = _tree(self.pid)
            if not procs:
                break
            ram = _rss_mb(procs)
            if ram is not None:
                self.peak_ram_mb = max(self.peak_ram_mb or 0.0, ram)
            vram = _vram_mb([p.pid for p in procs])
            if vram is not None:
                self.peak_vram_mb = max(self.peak_vram_mb or 0.0, vram)
            time.sleep(self.interval)

    def stop(self) -> dict:
        self._stop.set()
        self._thread.join(timeout=5)
        r = lambda v: None if v is None else round(v, 1)
        return {"peak_ram_mb": r(self.peak_ram_mb), "peak_vram_mb": r(self.peak_vram_mb)}
