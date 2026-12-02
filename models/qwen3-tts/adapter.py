"""Qwen3-TTS 12Hz 1.7B Base adapter: documented API (github.com/QwenLM/Qwen3-TTS README).

The README loads with attn_implementation="flash_attention_2" (NVIDIA-only). This adapter uses
transformers' standard "sdpa" attention instead, an option the loader already exposes.
"""

import cvt_adapter

REPO = "Qwen/Qwen3-TTS-12Hz-1.7B-Base"


def load(job):
    import torch
    from huggingface_hub import snapshot_download
    from qwen_tts import Qwen3TTSModel

    device = cvt_adapter.torch_device(job.backend)
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    # from_pretrained(<repo id>) queries the Hub API even when the files are cached, which fails
    # offline. The local snapshot folder is accepted the same way and needs no network.
    local = snapshot_download(REPO)
    model = Qwen3TTSModel.from_pretrained(
        local,
        device_map="cuda:0" if device == "cuda" else "cpu",
        dtype=dtype,
        attn_implementation=job.settings.get("attn_implementation", "sdpa"),
    )
    ref = job.reference
    prompt = model.create_voice_clone_prompt(ref_audio=ref["wav"], ref_text=ref["transcript"],
                                             x_vector_only_mode=False)
    return {"model": model, "prompt": prompt}, cvt_adapter.device_of(model)


def synthesize(state, job, sentence, seed):
    wavs, sr = state["model"].generate_voice_clone(
        text=sentence["text"],
        language=job.settings.get("language", "Spanish"),
        voice_clone_prompt=state["prompt"],
    )
    return wavs[0], sr


if __name__ == "__main__":
    raise SystemExit(cvt_adapter.main(load, synthesize))
