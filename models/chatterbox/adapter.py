"""Chatterbox Multilingual adapter: documented API (github.com/resemble-ai/chatterbox README).

ChatterboxMultilingualTTS.from_pretrained(device=..., t3_model="v3") and
generate(text, language_id="es", audio_prompt_path=<reference>).
"""

import cvt_adapter


def load(job):
    from chatterbox.mtl_tts import ChatterboxMultilingualTTS

    device = cvt_adapter.torch_device(job.backend)
    model = ChatterboxMultilingualTTS.from_pretrained(device=device, t3_model=job.settings.get("t3_model", "v3"))
    return model, device


def synthesize(model, job, sentence, seed):
    wav = model.generate(sentence["text"], language_id=job.settings.get("language_id", "es"),
                         audio_prompt_path=job.reference["wav"])
    return wav, model.sr


if __name__ == "__main__":
    raise SystemExit(cvt_adapter.main(load, synthesize))
