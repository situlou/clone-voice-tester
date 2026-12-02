"""OpenVoice V2 adapter, following upstream demo_part3.ipynb (github.com/myshell-ai/OpenVoice).

MeloTTS speaks the sentence with its Spanish base speaker; ToneColorConverter then moves it to the
reference voice. The V2 checkpoints come from the zip URL in docs/USAGE.md.

Privacy: se_extractor.get_se() writes reference segments to `target_dir`; it is pointed at the
job's private output folder, never the repo.
"""

import os
import subprocess
import sys
import urllib.request
import zipfile
from pathlib import Path

import cvt_adapter

CHECKPOINTS_URL = "https://myshell-public-repo-host.s3.amazonaws.com/openvoice/checkpoints_v2_0417.zip"


def _checkpoints() -> Path:
    root = Path(os.environ["CVT_CACHE_DIR"]) / "openvoice"
    ckpt = root / "checkpoints_v2"
    if not (ckpt / "converter" / "checkpoint.pth").exists():
        root.mkdir(parents=True, exist_ok=True)
        zpath = root / "checkpoints_v2_0417.zip"
        urllib.request.urlretrieve(CHECKPOINTS_URL, zpath)
        with zipfile.ZipFile(zpath) as z:
            z.extractall(root)
        zpath.unlink()
    return ckpt


def _unidic() -> None:
    """MeloTTS install step from its docs: `python -m unidic download` (Japanese dictionary)."""
    import unidic

    if not Path(unidic.DICDIR).joinpath("mecabrc").exists():
        subprocess.run([sys.executable, "-m", "unidic", "download"], check=True)


def load(job):
    import torch

    _unidic()
    from melo.api import TTS
    from openvoice import se_extractor
    from openvoice.api import ToneColorConverter

    device = "cuda:0" if cvt_adapter.torch_device(job.backend) == "cuda" else "cpu"
    ckpt = _checkpoints()
    converter = ToneColorConverter(str(ckpt / "converter" / "config.json"), device=device)
    converter.load_ckpt(str(ckpt / "converter" / "checkpoint.pth"))
    work = Path(job.output_dir) / "_openvoice"
    target_se, _ = se_extractor.get_se(job.reference["wav"], converter, target_dir=str(work / "processed"),
                                       vad=True)
    language = job.settings.get("melotts_language", "ES")
    tts = TTS(language=language, device=device)
    speaker_key = job.settings.get("base_speaker", "es")
    speaker_id = tts.hps.data.spk2id[speaker_key.upper()]
    source_se = torch.load(str(ckpt / "base_speakers" / "ses" / f"{speaker_key}.pth"), map_location=device)
    state = {"tts": tts, "converter": converter, "speaker_id": speaker_id, "source_se": source_se,
             "target_se": target_se, "work": work}
    return state, device


def synthesize(state, job, sentence, seed):
    src = state["work"] / "src.wav"
    state["tts"].tts_to_file(sentence["text"], state["speaker_id"], str(src), speed=1.0)
    out = state["work"] / "converted.wav"
    state["converter"].convert(audio_src_path=str(src), src_se=state["source_se"], tgt_se=state["target_se"],
                               output_path=str(out), message="@MyShell")
    import soundfile as sf

    audio, sr = sf.read(str(out), dtype="float32")
    return audio, sr


if __name__ == "__main__":
    raise SystemExit(cvt_adapter.main(load, synthesize))
