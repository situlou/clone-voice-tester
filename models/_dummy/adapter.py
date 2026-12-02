"""Test model: "clones" by writing a sine wave whose length follows the sentence (design item 28).

Settings (from model.yaml or the test's job): load_delay_s, gen_delay_s, fail_on (a sentence id),
fail_with ("oom" or "error"). Standard library only, so tests can run it with any Python.
"""

import math
import time

import cvt_adapter

SAMPLE_RATE = 16000


def load(job):
    if job.settings.get("atexit_file"):  # tests: cleanup registered with atexit must still run
        import atexit
        from pathlib import Path

        atexit.register(Path(job.settings["atexit_file"]).write_text, "cleaned", encoding="utf-8")
    time.sleep(float(job.settings.get("load_delay_s", 0)))
    return {"ready": True}, "cpu"


def synthesize(model, job, sentence, seed):
    s = job.settings
    if s.get("fail_on") == sentence["id"]:
        if s.get("fail_with") == "oom":
            raise RuntimeError("CUDA out of memory (dummy)")
        raise RuntimeError("dummy failure")
    time.sleep(float(s.get("gen_delay_s", 0)))
    seconds = max(0.5, 0.06 * len(sentence["text"]))
    freq = 180 + 20 * seed
    n = int(seconds * SAMPLE_RATE)
    return [0.3 * math.sin(2 * math.pi * freq * i / SAMPLE_RATE) for i in range(n)], SAMPLE_RATE


if __name__ == "__main__":
    raise SystemExit(cvt_adapter.main(load, synthesize))
