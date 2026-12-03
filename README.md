# clone-voice-tester

> **Resumen en español:** Este proyecto compara modelos de clonación de voz de código abierto
> para ver cuál copia mejor la voz de una persona real hablando **español dominicano**. Todo se
> ejecuta en un solo PC con Windows 11 y una tarjeta AMD Radeon RX 9060 XT. Cada modelo recibe la
> misma grabación de referencia y lee las mismas frases. Se puntúa en timbre, palabras, acento y
> naturalidad, más un puntaje general. Los resultados se generan automáticamente en las tablas de
> abajo. Ningún audio de la voz del autor se publica en este repositorio.

A benchmark of open-source voice-cloning models for **Dominican Republic Spanish (es-DO)**. It runs on
one Windows 11 PC with an AMD GPU and scores each model's clone of one real speaker.

> **Scope:** one speaker, one rater who is also the speaker, one dialect (es-DO), one PC, and a
> consumer microphone. These results describe this setup. They are not a general ranking. No score
> here separates a Dominican accent from a Cuban one.

**Status:** build steps 1–8 of 10 are done:
- project skeleton, privacy guard, `cvt doctor`, test sentences and `cvt record`
- Gate 0 `cvt desk`
- Gate 1 `cvt setup` and `cvt smoke`
- automatic scoring, `cvt score`
- Gate 2 `cvt run`
- blind ratings, `cvt rate` and `cvt reveal`
- result tables, `cvt report`

Gate 0 read all 21 model cards and sent 7 models to testing. The other 14 are excluded with a reason
code and a quote from their card.

Gate 1 ran a short test of those 7 models on an AMD RX 9060 XT (16 GB) under native Windows.
**4 models pass on the GPU:** XTTS-v2, VoxCPM2, Qwen3-TTS and Chatterbox. The other 3 are out:
- F5-TTS and Fish Audio S2 Pro need `torch.distributed`, which AMD's Windows PyTorch lacks. On the CPU
  they would take 191 and 93 minutes, over the 20-minute limit.
- OpenVoice V2 does not install on Windows.

Each model's status and reason are in `results/es-DO_v1/<id>/`. The 4 passing
models finished the full run (84 clips each, 3–10 minutes of generation). Their automatic scores are in
`scores.json` there. The blind ratings
of accent and naturalness are in `ratings.json`.

## What is measured

| KPI | Meaning | How |
| --- | --- | --- |
| Timbre ↑ | Sounds like the speaker | Speaker-embedding similarity to held-out real recordings (0–100, anchored) |
| Words ↑ | Says the words correctly | Whisper error rate compared with the speaker's own recording of the same sentence |
| Accent ↑ | Sounds Dominican | The speaker's blind rating on a fixed 1–5 scale |
| Natural ↑ | Sounds human | The speaker's blind rating on a fixed 1–5 scale |
| Overall ↑ | Summary | Average of the four, shown only when all four exist |

Every model must generate its full test run within **20 minutes**. Setup, download and model loading
don't count toward this limit. Models that can't run on this PC, or that don't support Spanish, are
listed with a reason code. See [docs/designs/clone-voice-tester.md](docs/designs/clone-voice-tester.md)
for the full method.

## Results

<!-- cvt:results:start -->
| Rank | Model | Status | Overall ↑ | Timbre ↑ | Words ↑ | Accent ↑ | Natural ↑ | Backend | Speed (RTF ↓) | Peak VRAM | Licence | Fine-tuned |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | Qwen3-TTS 12Hz 1.7B Base | ok | 82.6 | 88.7 | 97.7 | 59.4 | 84.4 | rocm | 1.24 | 7.9 GB | Apache-2.0 | no |
| ↳ | `qwen3-tts@ref-long` | ok | 84.0 (+3.8) | 91.5 (+2.8) | 97.4 (-0.3) | 75.0 (+15.6) | 71.9 (-3.1) | rocm | 1.53 | 8.4 GB | Apache-2.0 | no |
| ↳ | `qwen3-tts@ref-spont` | ok | 75.0 (-5.2) | 80.6 (-8.2) | 97.6 (-0.1) | 50.0 (-9.4) | 71.9 (-3.1) | rocm | 1.43 | 8.3 GB | Apache-2.0 | no |
| ↳ | `qwen3-tts@text-respelled` | ok | 78.1 (-2.1) | 88.4 (-0.4) | 95.8 (-1.9) | 53.1 (-6.3) | 75.0 (+0.0) | rocm | 1.33 | 7.9 GB | Apache-2.0 | no |
| 2 | VoxCPM2 (OpenBMB) | ok | 80.2 | 92.0 | 97.6 | 56.2 | 75.0 | rocm | 0.81 | 9.3 GB | Apache-2.0 | no |
| ↳ | `voxcpm2@ref-long` | ok | 76.2 (+1.4) | 94.0 (+2.0) | 98.4 (+0.7) | 46.9 (+3.1) | 65.6 (+0.0) | rocm | 1.22 | 13.1 GB | Apache-2.0 | no |
| ↳ | `voxcpm2@ref-spont` | ok | 73.8 (-1.0) | 83.8 (-8.2) | 98.8 (+1.1) | 50.0 (+6.2) | 62.5 (-3.1) | rocm | 1.36 | 10.6 GB | Apache-2.0 | no |
| ↳ | `voxcpm2@text-respelled` | ok | 74.0 (-0.8) | 91.3 (-0.7) | 95.4 (-2.3) | 56.2 (+12.4) | 53.1 (-12.5) | rocm | 0.98 | 9.3 GB | Apache-2.0 | no |
| 3 | Chatterbox Multilingual (Resemble AI) | ok | 59.7 | 90.0 | 95.5 | 9.4 | 43.8 | rocm | 1.32 | 6.2 GB | MIT | no |
| ↳ | `chatterbox@ref-spont` | ok | 51.7 (-1.8) | 84.0 (-6.1) | 97.6 (+2.2) | 9.4 (+0.0) | 15.6 (-3.2) | rocm | 1.50 | 6.4 GB | MIT | no |
| ↳ | `chatterbox@text-respelled` | ok | 54.8 (+1.4) | 89.9 (-0.1) | 91.9 (-3.5) | 12.5 (+3.1) | 25.0 (+6.2) | rocm | 1.78 | 6.1 GB | MIT | no |
| 4 | Coqui XTTS-v2 | ok | 47.4 | 79.1 | 98.1 | 0.0 | 12.5 | rocm | 0.42 | 4.4 GB | Coqui Public Model License (weights); MPL-2.0 (code) | no |

↳ rows are Phase 1.5 variants. The change from the base model is in parentheses. Accent, Natural and Overall changes use the base model's ratings from the same session, not the row above.

<!-- cvt:results:end -->

### What the variant names mean

A name like `qwen3-tts@ref-long` means: the model `qwen3-tts`, run again with one input changed. The model
itself does not change. These variants (Phase 1.5) test cheap ways to make the accent more Dominican.

| Name | What changes | Question it answers |
| --- | --- | --- |
| no `@` | Nothing. The normal run: a short clip of the author reading (21.85 s), and normal spelling. | How good is the model by default? |
| `@ref-long` | A longer clip of the author reading (84.5 s). | Does hearing more of the voice help? |
| `@ref-spont` | A clip of the author talking freely, not reading (54.5 s). "Spont" is short for spontaneous. | Does natural speech carry more accent? |
| `@text-respelled` | The sentences are spelled the way a Dominican says them. Same clip as the normal run. | Does writing the accent help? |

Example of respelling (sentence S04):

- Normal: `Ayer compramos pescado fresco en el mercado y lo cocinamos con limón y ajo.`
- Respelled: `Ayer compramo' pecao fresco en el mercado y lo cocinamo' con limón y ajo.`

Words is always scored against the normal spelling. Chatterbox has no `@ref-long` run because it uses only
the first 10 seconds of a clip.

### Excluded models

<!-- cvt:excluded:start -->
| Model | Stage | Reason | Evidence | Date |
| --- | --- | --- | --- | --- |
| Bark (Suno) | desk | `NO_ZERO_SHOT_CLONING` | Bark does not currently support custom voice cloning. | 2026-12-01 |
| Breeze TTS 2 | desk | `NOT_SPANISH` | Generates natural English and Chinese speech with a single model. | 2026-12-01 |
| Chatterbox Multilingual (Resemble AI) @ref-long | run | `VARIANT_NOT_APPLICABLE` | n/a: the model uses at most 10 s of reference audio | 2026-12-03 |
| CosyVoice2-0.5B (FunAudioLLM) | desk | `NOT_SPANISH` | The only list naming Spanish ("Covers 9 common languages (... Spanish ...)") describes Fun-CosyVoice 3.0, not CosyVoice2. | 2026-12-01 |
| Dia 1.6B (Nari Labs) | desk | `NOT_SPANISH` | The model only supports English generation at the moment. | 2026-12-01 |
| F5-TTS with Spanish weights (jpgallegoar/F5-Spanish) | smoke | `TIMEBOX_EXCEEDED:projected` | backend cpu, device cpu | 2026-12-02 |
| Fish Audio S2 Pro (fish-speech) | smoke | `TIMEBOX_EXCEEDED:projected` | backend cpu, device cpu | 2026-12-02 |
| GLM-TTS (Zhipu AI) | desk | `NOT_SPANISH` | Bilingual Support: Optimized for Chinese and English mixed text. | 2026-12-01 |
| IndexTTS-2 (bilibili) | desk | `NOT_SPANISH` | The IndexTTS-2 card tags only English and Chinese. The README says IndexTTS-2.5 "supports Chinese, English, Japanese, Spanish and Arabic". | 2026-12-01 |
| NVIDIA Magpie TTS Multilingual 357M | desk | `NO_ZERO_SHOT_CLONING` | This release also removed zero-shot voice-cloning capability for security reasons. | 2026-12-01 |
| MetaVoice-1B v0.1 | desk | `NOT_SPANISH` | Emotional speech rhythm and tone in English. | 2026-12-01 |
| OpenVoice V2 (MyShell) | smoke | `INSTALL_FAILED` | backend None, device None | 2026-12-02 |
| Orpheus 3B Spanish/Italian research release (Canopy Labs) | desk | `CUDA_ONLY_DEP:vllm` | pip install orpheus-speech # uses vllm under the hood for fast inference | 2026-12-01 |
| Step-Audio-EditX (StepFun) | desk | `NOT_SPANISH` | Excellent zero-shot TTS cloning for Mandarin, English, Sichuanese, and Cantonese. (Spanish appears only in the "Feature Support Plan".) | 2026-12-01 |
| StyleTTS 2 (LibriTTS checkpoint) | desk | `NOT_SPANISH` | You can train on any language you want, but you will need to use a pre-trained PL-BERT model for that language. | 2026-12-01 |
| VibeVoice 1.5B (Microsoft) | desk | `NOT_SPANISH` | the model is trained only on English and Chinese data | 2026-12-01 |
| Voxtral TTS (Voxtral-4B-TTS-2603) | desk | `NO_ZERO_SHOT_CLONING` | Open weights ship "20 preset voices"; the card says "For voice customization, visit our AI Studio" (hosted). | 2026-12-01 |
| Zonos v0.1 transformer (Zyphra) | desk | `NOT_SPANISH` | Multilingual support: Zonos-v0.1 supports English, Japanese, Chinese, French, and German | 2026-12-01 |
<!-- cvt:excluded:end -->

### Test system

<!-- cvt:system:start -->
| Item | Value |
| --- | --- |
| Windows | 11 (10.0.26300) |
| CPU | AMD64 Family 26 Model 68 Stepping 0, AuthenticAMD |
| GPU | AMD Radeon RX 9060 XT, 15.9 GB, driver 32.0.32029.2010 |
| Checked | 2026-12-01 |
<!-- cvt:system:end -->

## The `cvt` tool

`cvt` stands for **c**lone-**v**oice-**t**ester. It is the command-line tool that runs the whole
benchmark: you type `cvt` followed by a command. It lives in its own Python environment in `harness/`, so
run it from the repo folder like this:

```powershell
uv run --project harness cvt <command>
uv run --project harness cvt --help      # list available commands
```

> **ES:** `cvt` son las iniciales de *clone-voice-tester*. Es la herramienta de línea de comandos que
> maneja todo el benchmark. Se ejecuta con `uv run --project harness cvt <comando>`.

| Command | What it does | Status |
| --- | --- | --- |
| `cvt init --data-dir <path>` | Sets this computer's private data folder (saved in `cvt.local.yaml`, never committed). | available |
| `cvt install-tools` | Installs external programs (espeak-ng) inside the project's `tools/` folder, like `npm install`. Nothing is installed into Windows. | available |
| `cvt doctor` | Checks the PC: GPU, installed tools, the `CVT_DATA_DIR` folder, and the privacy hook (which it turns on). `--probe-backends` also tests whether PyTorch can use the GPU (ROCm), the CPU, or DirectML. | available |
| `cvt privacy-check` | Blocks audio, model weights, archives, files over 1 MB, and your Windows home path or username. Git runs it on every commit. | available |
| `cvt record` | Guided recording of your voice, set by set (`--set A`, `--status`, `--list-devices`). See [docs/RECORDING.md](docs/RECORDING.md). | available (sets A–D; E comes before Phase 2) |
| `cvt desk [id...]` | Gate 0: reads each `models/<id>/model.yaml` (filled from the model card) and marks the model `candidate` or `excluded` with a reason code such as `NOT_SPANISH`. Writes `results/<version>/<id>/status.json`. | available |
| `cvt setup <id>` | Builds the model's locked environment (`--backend rocm\|cpu`) and downloads its weights into the data folder. | available |
| `cvt smoke <id>` | Gate 1: 3 sentences with your set-A reference, run twice (warm-up, then measured). Records the device actually used, speed (real-time factor), peak VRAM/RAM, and whether a full run fits in 20 minutes. Tries the next backend on hardware failures. | available |
| `cvt setup _scoring` | Builds the separate scoring environment (CPU) and downloads the pinned scorers: ECAPA and WavLM speaker encoders, Whisper large-v3, a wav2vec2 phoneme recognizer, UTMOS22, and the 20 floor voices. | available |
| `cvt score <id>\|--all` | Automatic scores on stored clips. **Timbre** is speaker similarity to your set B, scaled between other speakers (0) and your own recordings (100). **Words** is Whisper's error rate compared with your own reading of the same sentence. Also reported: **accent markers** (the share of your Caribbean sounds the clip reproduces) and **UTMOS**. `--gate smoke` gives a private preview; `--self-check` scores your own set C. | available |
| `cvt run <id>\|--all` | Gate 2: all sentences × 3 seeds, with the 20-minute limit. Only for models that passed Gate 1. `--force` replaces an earlier run and its clips. | available |
| `cvt rate --dimension accent\|natural` | Your blind listening ratings in a local web page (Spanish). One session per dimension; an unfinished session resumes. | available |
| `cvt reveal` | Matches finished sessions to models and writes averages to `results/`. Run it after rating **both** dimensions. | available |
| `cvt report` | Writes the tables in this README and [docs/RESULTS.md](docs/RESULTS.md). | available |
| `cvt variants`, `cvt variant` | Phase 1.5: cheap accent fixes on the best models. `cvt variants --pick` chooses them; `cvt variant <id> --name <variant>` generates and scores one. Rate them with `cvt rate --phase variants`. | available |
| `cvt ft-smoke`, `cvt finetune` | Phase 2: fine-tuning on your voice. | planned (step 10) |
| `cvt clean` | Deletes an excluded model's environment and weights. | planned |

## Quick start (Windows 11)

1. Follow [docs/SETUP_WINDOWS.md](docs/SETUP_WINDOWS.md). You need uv, Git and ffmpeg.
2. Choose this computer's private data folder. It must be outside the repo, ideally with no spaces:

   ```powershell
   uv run --project harness cvt init --data-dir "F:\cvt"
   ```

   This is saved in `cvt.local.yaml`, which is never committed. Each computer sets its own.
3. Install the project's tools and check the PC:

   ```powershell
   uv run --project harness cvt install-tools
   uv run --project harness cvt doctor
   uv run --project harness cvt doctor --probe-backends   # downloads several GB for ROCm
   ```

## Privacy

Your voice is biometric data. Everything that contains it lives in `CVT_DATA_DIR`, outside the repo:
recordings, generated clips, speaker embeddings, fine-tuned checkpoints, rating keys and full logs.
The repo holds code, sentence text and score files only. `.githooks/pre-commit` blocks audio, weights,
archives, files over 1 MB, and your Windows home path or username. `cvt doctor` turns the hook on.

## Licence

MIT for this project's code (see [LICENSE](LICENSE)). Each model keeps its own licence.
