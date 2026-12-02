"""VoxCPM2 adapter: documented public API only (github.com/OpenBMB/VoxCPM README).

Phase 1 uses "Controllable Voice Cloning" (reference audio only). With settings.mode = "ultimate"
it uses "Ultimate Cloning" (prompt_wav_path + prompt_text + reference_wav_path), a Phase 1.5 variant.
"""

import cvt_adapter


def load(job):
    from voxcpm import VoxCPM

    model = VoxCPM.from_pretrained("openbmb/VoxCPM2", load_denoiser=False)
    return model


def synthesize(model, job, sentence, seed):
    ref = job.reference
    if job.settings.get("mode") == "ultimate":
        wav = model.generate(text=sentence["text"], prompt_wav_path=ref["wav"],
                             prompt_text=ref["transcript"], reference_wav_path=ref["wav"])
    else:
        wav = model.generate(text=sentence["text"], reference_wav_path=ref["wav"])
    return wav, model.tts_model.sample_rate


if __name__ == "__main__":
    raise SystemExit(cvt_adapter.main(load, synthesize))
