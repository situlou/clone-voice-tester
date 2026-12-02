"""F5-TTS adapter with the community Spanish checkpoint (jpgallegoar/F5-Spanish).

Official f5_tts.api.F5TTS, unchanged. The checkpoint and vocab come from the Spanish repo; the
model config is F5TTS_Base, the architecture that checkpoint was trained from (upstream SHARED.md:
"F5-TTS Base @ es @ jpgallegoar").
"""

import cvt_adapter

SPANISH_REPO = "jpgallegoar/F5-Spanish"


def load(job):
    from f5_tts.api import F5TTS
    from huggingface_hub import hf_hub_download

    s = job.settings
    ckpt = hf_hub_download(SPANISH_REPO, s.get("ckpt_file", "model_1250000.safetensors"))
    vocab = hf_hub_download(SPANISH_REPO, "vocab.txt")
    device = cvt_adapter.torch_device(job.backend)
    model = F5TTS(model=s.get("model", "F5TTS_Base"), ckpt_file=ckpt, vocab_file=vocab, device=device)
    return model, device


def synthesize(model, job, sentence, seed):
    ref = job.reference
    wav, sr, _ = model.infer(ref_file=ref["wav"], ref_text=ref["transcript"], gen_text=sentence["text"],
                             seed=seed, show_info=lambda *a, **k: None)
    return wav, sr


if __name__ == "__main__":
    raise SystemExit(cvt_adapter.main(load, synthesize))
