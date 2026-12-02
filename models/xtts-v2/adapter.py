"""XTTS-v2 adapter: coqui-tts (the maintained fork on PyPI, idiap/coqui-ai-TTS), documented API.

    tts = TTS("tts_models/multilingual/multi-dataset/xtts_v2").to(device)
    wav = tts.tts(text=..., speaker_wav=<reference>, language="es")

The weights are under the Coqui Public Model License (non-commercial). Coqui asks you to accept it
on first download; set accept_cpml: true in model.yaml settings once you have read it
(https://coqui.ai/cpml).
"""

import os

import cvt_adapter

MODEL = "tts_models/multilingual/multi-dataset/xtts_v2"
SAMPLE_RATE = 24000  # XTTS-v2 card: "24khz sampling rate"


def load(job):
    if job.settings.get("accept_cpml"):
        os.environ["COQUI_TOS_AGREED"] = "1"
    elif os.environ.get("HF_HUB_OFFLINE") != "1":
        raise RuntimeError("XTTS-v2 weights need the Coqui Public Model License accepted: "
                           "set accept_cpml: true in models/xtts-v2/model.yaml settings")
    from TTS.api import TTS

    device = cvt_adapter.torch_device(job.backend)
    return TTS(MODEL).to(device), device


def synthesize(tts, job, sentence, seed):
    wav = tts.tts(text=sentence["text"], speaker_wav=job.reference["wav"],
                  language=job.settings.get("language", "es"))
    return wav, SAMPLE_RATE


if __name__ == "__main__":
    raise SystemExit(cvt_adapter.main(load, synthesize))
