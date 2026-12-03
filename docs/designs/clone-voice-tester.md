# clone-voice-tester: Dominican Spanish Voice-Cloning Benchmark

*   **Author:** Situlou
*   **Status:** Proposed
*   **Date:** 2026-12-01

--------------------------------------------------------------------------------

## Overview

clone-voice-tester is a public GitHub project. It measures how well open-source voice-cloning models copy one real person's voice, the author's, speaking **Dominican Republic Spanish (es-DO)**. Everything runs on the author's own PC under native Windows 11.

The author records his voice once. Each candidate model clones that voice and reads the same fixed set of Spanish sentences. The project scores every model on four things:

- **Timbre:** does it sound like the author?
- **Words:** does it say the words correctly?
- **Accent:** does it sound Dominican?
- **Naturalness:** does it sound human?

It also combines them into an **Overall** score. A script writes the results into a table in `README.md`. Models that cannot run, or that do not support Spanish, appear in a second table with the reason.

After the base benchmark (Phase 1), the project tries cheap accent fixes on the best models (Phase 1.5). These change only the inputs: a longer reference clip, spontaneous speech as the reference, and sentences respelled the way they are pronounced. Then it tries to fine-tune every surviving model on more of the author's voice (Phase 2), to fix the accent. Fine-tuned models appear as extra rows. Models that cannot be fine-tuned on this PC keep their base result, and the reason is documented.

**Fixed environment:**

| Item | Value |
| --- | --- |
| OS | Windows 11 Pro, native only: no WSL, Docker, Linux, or cloud |
| CPU | AMD Ryzen 5 9600X, 6 cores / 12 threads |
| RAM | 31 GB |
| GPU | AMD Radeon RX 9060 XT, 16 GB VRAM. No NVIDIA card, so no CUDA |
| Disk | 144–699 GB free per drive. The project lives on `E:\` |
| Recording | One basic microphone in an ordinary, untreated room |

## The Problem

The author wants a voice clone that sounds like him, *including his Dominican accent*. He has tried two open-source models:

- **Chatterbox** gave weak results.
- **VoxCPM2** was better, but its accent drifts. Some sentences sound like a speaker from Spain, others like a Cuban speaker.

There are at least 21 open-source cloning models, and nobody has published how they compare for this case. Public comparisons such as TTS Arena don't match it in three ways:

1. **Language.** They are mostly English. Where they cover Spanish, it is Spain or Mexican Spanish, not Caribbean or Dominican.
2. **Voices.** They score generic voices, not the voice of the person being cloned.
3. **Hardware.** They run on NVIDIA GPUs under Linux. Many of these models need NVIDIA-only (CUDA) libraries and may not run at all on an AMD card under Windows.

So the author cannot tell three things without testing each model himself:

- which models run on his PC at all
- which ones copy his voice best
- whether any of them can be fixed for the Dominican accent by training on his own voice

Testing by hand, one model at a time, is slow. It is also not comparable between models, because each try uses a different recording, different sentences, and a different judgement on a different day.

**Proposed solution, in one paragraph:**
- **Filter first:** check each model card for Spanish support and Windows/AMD blockers before installing anything.
- **Run the survivors under the same conditions:** the same reference recording, the same sentences, and the same random seeds.
- **Score each clone against a real recording of the author saying the same sentence:** automatic tools score timbre and words, and the author's blind listening ratings score accent and naturalness.
- **Record every failure with a reason code,** and generate the README table from the results.
- **Then try fine-tuning on each survivor,** and show the before and after.

**Limits the results must state openly:**
- one speaker
- one rater, who is also the speaker
- one dialect
- one PC and one consumer microphone

The results describe this setup and do not claim to apply to other voices or machines. No tool, human or automatic, can reliably separate a Dominican accent from a Cuban one, because both share most Caribbean Spanish features. The accent score can tell "Spain or Mexico" from "Caribbean", and "generic Caribbean" from "sounds like me". It cannot prove "Dominican rather than Cuban".

## Goals

1.  **Desk-check all 21 listed models.** Every model ends with a recorded status: `excluded` with a reason code and evidence, or advanced to testing. Nothing is dropped silently.
2.  **Smoke-test every desk-check survivor on this PC.** That means one reference clip and three sentences. Record the device actually used (ROCm GPU, ONNX-DirectML, or CPU), load time, speed (real-time factor), peak VRAM and RAM, or the failure reason code.
3.  **Fully score every smoke-test survivor on the same inputs:**
    - the same versioned sentence set (`es-DO_v1`, about 20–30 sentences)
    - the same reference clips
    - 3 fixed seeds per sentence
    
    Four KPIs, each mapped to 0–100 with fixed anchors, higher is better:
    - **Timbre:** speaker similarity to held-out real recordings. The author compared with himself sets the 100 mark.
    - **Words:** Whisper word error rate compared with the author's own error rate on the same sentence.
    - **Accent:** the author's model-blind rating on a fixed 1–5 scale, plus an optional automatic check of specific accent features.
    - **Naturalness:** the author's model-blind rating, plus an automatic naturalness score as a secondary number.
    
    **Overall** is the average of the four. It appears only when all four exist.
4.  **Keep CPU-only models in the benchmark, inside a fixed time limit.** Mark their device and speed clearly. **Generating the full run (Gate 2) has a hard limit of 20 minutes per model.** Installing, downloading and loading the model don't count. A model that goes over is stopped, recorded as `TIMEBOX_EXCEEDED` with its measured speed, and the tool moves to the next model. In practice this removes most large models that only run on the CPU.
5.  **Fine-tune every Phase 1 survivor (Phase 2).**
    - A model that passes a short training smoke test is fine-tuned on the author's voice and scored again on the same frozen Phase 1 evaluation set. It appears as a new row, for example `xtts-v2+ft-es-DO-v1`, next to its unchanged base row.
    - A model that cannot be trained here keeps only its base row, with an `FT_*` reason code.
    - If no model can be trained on this PC, the README says: "Fine-tuning can't be done on this PC."
6.  **Generate the README table from result files with one command.** Nobody edits the table by hand. Every run records the software versions, model versions, data hashes, seeds, and device used, so another person can see exactly what was tested.
7.  **Keep the public repository free of the author's voice:** no raw recordings, generated clips, fine-tuned weights, speaker embeddings, rating answer key, or Windows username in committed files. A pre-commit check enforces this from the first commit.
8.  **Make adding a model later a matter of adding one folder,** with no change to the main scripts.
9.  **Try cheap accent fixes before fine-tuning (Phase 1.5).** Take the top 3 Phase 1 models by Accent score, plus VoxCPM2 if it is not among them and completed Phase 1. Run each through three declared input variants:
    - `ref-long`: a 60 s reference clip, or the longest the model accepts if that is over 20 s
    - `ref-spont`: a reference clip cut from the author's spontaneous speech
    - `text-respelled`: test sentences respelled the way a Dominican speaker says them
    
    Each variant is scored and rated for accent like a model and appears as its own row, for example `voxcpm2@ref-spont`. Model code is never changed.

## Non-Goals

*   **Closed or paid services** such as ElevenLabs. Only open-source models with downloadable weights.
*   **WSL2, Docker, Linux, dual-boot, or cloud GPUs**, for testing or for fine-tuning.
*   **Speakers other than the author, and raters other than the author** in v1. The ratings data keeps a `rater_id` field so other raters can be added later.
*   **Languages or dialects other than es-DO** in this version.
*   **Claiming the results apply to other voices, microphones, or machines.**
*   **A score that separates Dominican from Cuban accents.**
*   **Real-time or streaming speed.** Speed is recorded for information, not ranked.
*   **Publishing the author's voice** in any form: recordings, generated clips, fine-tuned checkpoints, or demo audio.
*   **Changing model code to make it run.** Upstream code runs as published, at a pinned commit. The project may only:
    - choose which PyTorch build to install (ROCm, DirectML, or CPU)
    - set options and environment variables the model already offers
    
    No patches and no community forks. A model that needs a code change to run is excluded with its reason code.
*   **A general benchmarking framework or a web UI for the public.** The only UI is a local rating page for the author.

## Open Questions

All policy questions from the brief are settled. Their values are listed under *Decided values* in the Detailed Implementation Plan. What remains are facts to check before the matching code is written:

*   **To verify:** does AMD's ROCm PyTorch for Windows support the RX 9060 XT (gfx1200), and for which Python versions? The author expects it does. `cvt doctor` confirms it on the first run (build step 1).
*   **Decided by testing, not in advance:** official Spanish support, zero-shot cloning, and open weights that run without vLLM, for each of the 21 models. Gate 0 (`cvt desk`) and Gate 1 (`cvt smoke`) settle this, model by model.
*   **To verify:** XTTS-v2's original package (`coqui-ai/TTS`) is archived, and only the community fork is maintained. Under the no-forks rule, the original package must still install on a Python version that AMD's ROCm wheels support. If it doesn't, XTTS-v2 is excluded with `INSTALL_FAILED`.

## Critical User Journeys (CUJs)

### CUJ 1: Check the PC before anything else

*   **Given**: Windows 11 with the AMD Adrenalin driver, uv, ffmpeg and espeak-ng installed. `CVT_DATA_DIR` points to a folder outside the repo, for example `E:\cvt`.
*   **When**: The author runs `cvt doctor`.
*   **Then**: The command:
    - lists the GPU, driver, ROCm/PyTorch, Python, ffmpeg and espeak-ng versions
    - runs a small fp16, bf16 and fp32 maths and conv1d test on the GPU and on the CPU
    - reports which backends work (`rocm`, `directml`, `cpu`)
    - checks that the git privacy hook is installed
    - writes `results/system/doctor.json`
    
    If ROCm does not work on the RX 9060 XT, it says so plainly, and every later step uses the next backend that works.

### CUJ 2: Record the author's voice once

*   **Given**: The sentence set `eval/sentences/es-DO_v1.tsv` and the recording prompts `eval/prompts/` exist. Windows audio enhancements are switched off.
*   **When**: The author runs `cvt record --set A|B|C|D|E`.
*   **Then**: For each prompt, the tool shows the text, records one take at 48 kHz/24-bit mono, lets the author keep it or redo it, and saves it under `CVT_DATA_DIR\data\recordings\<set>\`. A manifest records the levels, room noise estimate and file hashes. A check fails the step if any audio file appears in more than one set.

### CUJ 3: Desk-check a model (Gate 0)

*   **Given**: A folder `models/<id>/` with a `model.yaml` filled in from the model card.
*   **When**: The author runs `cvt desk`.
*   **Then**: Every model gets a Gate 0 status (`candidate` or `excluded`). Excluded models get a reason code (for example `NOT_SPANISH`), the quoted line from the model card, and the date checked. The results are written to `results/es-DO_v1/<id>/status.json`.

### CUJ 4: Smoke-test and then fully run a model (Gates 1 and 2)

*   **Given**: The model's status is `candidate`.
*   **When**: The author runs `cvt setup <id>`, then `cvt smoke <id>`, then `cvt run <id>`.
*   **Then**:
    - `setup` builds a locked uv environment for the model and downloads the weights at a pinned revision.
    - `smoke` generates three sentences and records the backend used, speed, and peak VRAM/RAM, or a failure code.
    - `run` generates every sentence × 3 seeds into `CVT_DATA_DIR\artifacts\es-DO_v1\<id>\`.
    
    A model that hangs or crashes the GPU driver hits a timeout and gets a status. It never blocks the next model.

### CUJ 5: Score automatically

*   **Given**: Generated clips and the author's real recordings exist.
*   **When**: The author runs `cvt score <id>` (or `--all`).
*   **Then**: In the separate scoring environment, every clip is resampled, loudness-normalized and trimmed. Timbre, words and the automatic naturalness and accent checks are computed against the real twin recordings. Scores only go to `results/es-DO_v1/<id>/scores.json`. Scoring can be repeated later on the stored clips without generating them again.

### CUJ 6: Rate blind

*   **Given**: Scored clips exist for at least one model.
*   **When**: The author runs `cvt rate --dimension accent` (later `--dimension natural`).
*   **Then**: A local page in the browser plays clips under random IDs. Hidden real recordings, a low-quality anchor clip, and about 10% repeated clips are mixed in. Each rating saves immediately, and a session can stop and resume. The ID-to-model key stays in `CVT_DATA_DIR` until `cvt reveal` matches the ratings to models.

### CUJ 7: Publish results

*   **Given**: Scores and revealed ratings exist.
*   **When**: The author runs `cvt report`, then commits.
*   **Then**:
    - The README tables between marker comments are rewritten: the main results, the excluded models, and the system details.
    - `docs/RESULTS.md` gets the raw sub-scores.
    - The pre-commit hook blocks any audio, weights, embeddings, archives, or files containing the Windows username.

### CUJ 8: Fine-tune (Phase 2)

*   **Given**: Phase 1 is complete, and training recordings (set E) exist.
*   **When**: The author runs `cvt ft-smoke <id>`, and then `cvt finetune <id>` if it passes.
*   **Then**:
    - **Smoke test passes:** the model is fine-tuned with its upstream training script and scored on the same Phase 1 set. It appears as `<id>+ft-es-DO-v1` next to the base row.
    - **Smoke test fails:** the base row stays and gets an `FT_*` reason code.
    - **Nothing can be fine-tuned:** the README says "Fine-tuning can't be done on this PC."
    
    The fine-tuned weights stay in `CVT_DATA_DIR` and are never committed.

### CUJ 9: Add a new model later

*   **Given**: A new open-source model is released.
*   **When**: Someone adds `models/<new-id>/` (with `model.yaml`, `adapter.py` and a lock file) and runs CUJs 3–7 for it.
*   **Then**: The model appears in the tables with no change to the `cvt` scripts. If the benchmark version (sentences or scorers) is unchanged, earlier results stay valid.

### CUJ 10: Someone else runs it with their own voice

*   **Given**: A clone of the public repo on another Windows PC.
*   **When**: They set `CVT_DATA_DIR`, run `cvt doctor`, record their own sets, and run CUJs 3–7.
*   **Then**: They get their own tables. None of the author's audio is needed or included.

### CUJ 11: Try cheap accent fixes (Phase 1.5)

*   **Given**: Phase 1 is scored and rated for all survivors.
*   **When**: The author runs `cvt variants --pick`, then `cvt variant <id> --name ref-long|ref-spont|text-respelled` for each pick.
*   **Then**:
    - `--pick` lists the top 3 models by Accent, plus VoxCPM2.
    - Each variant run uses the same seeds, the 20-minute generation limit, scoring and rating as Phase 1.
    - Rows `<id>@<variant>` appear under their base model, with the change per KPI.
    - If a variant raises Accent by 1 rating point (25 on the 0–100 scale) or more without lowering Words or Timbre by more than 10, the README notes that this model may not need fine-tuning.

## Technical Plan (Architecture)

### Design rules

1.  **The main tool never imports model code.** Each model runs as a separate process in its own uv environment, so conflicting PyTorch or Python versions can't break each other or the main tool.
2.  **Files in, files out.** The main tool hands a model a job file (JSON) and reads back audio files plus a result file (JSON). This file contract is the only connection.
3.  **Scoring is separate from generation.** All metrics run in one frozen scoring environment, on stored audio, so a scorer update never needs the model environments to be rebuilt.
4.  **Private data lives outside the repo.** Everything containing the author's voice or identity sits under `CVT_DATA_DIR` (default `E:\cvt`). The repo holds code, configs, sentence text, and score files only.
5.  **Results flow one way.** Model configs feed runs, runs produce result files, and result files produce the README. Nothing is edited by hand downstream.
6.  **Upstream code runs as published.** The project chooses only the PyTorch build and the settings each model already offers.

### Data flow

```text
                  repo (public)                         CVT_DATA_DIR = E:\cvt (private)
  ┌──────────────────────────────────────┐    ┌────────────────────────────────────────────┐
  │ eval/sentences/es-DO_v1.tsv           │    │ data/recordings/{A,B,C,D,E}/*.wav           │
  │ eval/prompts/*.tsv                    │──▶ │   (cvt record)                              │
  │ models/<id>/model.yaml, adapter.py,   │    │ envs/<id>/        (uv venv per model)       │
  │            uv lock                    │    │ envs/_scoring/    (uv venv for scoring)     │
  └──────────────────────────────────────┘    │ cache/hf, cache/torch, cache/uv             │
                 │                             │ artifacts/es-DO_v1/<id>/*.wav  (generated)  │
                 ▼                             │ ratings/*.csv, ratings/key.json             │
        ┌─────────────────┐  job.json          │ checkpoints/<id>+ft-*/ (fine-tuned weights) │
        │   cvt (main      │──────────────────▶ │ logs/*.jsonl (full paths)                   │
        │   tool, own env) │◀────────────────── └────────────────────────────────────────────┘
        └─────────────────┘  result.json + wavs            │
          │      │      │                                  │ normalized copies
          │      │      └──── cvt rate (local page) ◀──────┤
          │      └────────── cvt score (_scoring env) ◀────┘
          ▼
  results/es-DO_v1/<id>/{status,run,scores,ratings}.json   (scores only, no paths, no audio)
          │
          ▼  cvt report
  README.md tables (between markers) + docs/RESULTS.md
```

### Components

**1. `cvt`, the main command-line tool** (`harness/`, its own uv environment, Python 3.12)

| Command | Does |
| --- | --- |
| `doctor` | Checks the system and GPU, finds which backends work, checks the privacy hook (CUJ 1) |
| `record --set X` | Guided recording of sets A–E (CUJ 2) |
| `desk` | Gate 0 statuses from each `model.yaml` (CUJ 3) |
| `setup <id>` | Builds the model's uv environment from its lock file and downloads weights at a pinned revision |
| `smoke <id>` | Gate 1: 3 sentences, 1 seed |
| `run <id>` | Gate 2: all sentences × 3 seeds |
| `score <id>\|--all` | Runs the scoring environment |
| `rate --dimension accent\|natural` | Starts the local blind-rating page |
| `reveal` | Matches ratings to models using the private key |
| `report` | Rewrites the README tables and `docs/RESULTS.md` |
| `ft-smoke <id>`, `finetune <id>` | Phase 2 |
| `clean <id>` | Deletes an excluded model's environment and weights, keeping its status |

`cvt` runs each step as a separate process with a time limit. If a model hangs or crashes the GPU driver, the process is stopped, the status is recorded (`TIMEBOX_EXCEEDED` or `DRIVER_CRASH`), and the tool moves on. Models run one at a time, since there is a single GPU.

**2. Model folders** (`models/<id>/`): one per model, adding no code to `cvt`.

- **`model.yaml`:** the model's details.
  - Identity: name, upstream repo URL and commit, Hugging Face ID and revision, licence.
  - Gate 0 facts: Spanish support with a quoted line from the model card, zero-shot cloning, training code, known CUDA-only dependencies.
  - Settings: Python version, backends to try in order, longest reference clip it accepts, whether it needs the reference transcript, inference settings.
  - Fine-tuning: whether upstream training code exists, and its entry point.
- **`adapter.py`:** a small script that runs *inside the model's environment*. It reads `job.json`, calls the model's public Python API or command line exactly as upstream documents it, writes the WAV files, and writes `result.json`. It contains no copies of or changes to upstream code.
- **Lock file:** `pyproject.toml` plus `uv.lock`, pinning every package, including the chosen PyTorch build.

**3. Backend selection.** Each model tries the backends listed in its `model.yaml`, in this order:

1.  **`rocm`:** AMD's ROCm build of PyTorch for Windows. ROCm PyTorch exposes the AMD GPU through the same `torch.cuda` interface, so upstream code that calls `.cuda()` works unchanged. What fails are compiled NVIDIA-only add-ons such as flash-attn, deepspeed, custom CUDA kernels, vLLM and Triton.
2.  **`directml`:** only for models that ship ONNX files upstream, run with ONNX Runtime DirectML. It is not used for PyTorch models.
3.  **`cpu`:** the CPU build of PyTorch, in fp32.

Each backend is a separate locked environment variant (`envs/<id>-rocm`, `envs/<id>-cpu`). The adapter reports the device its model weights actually sit on after loading. If the job asked for `rocm` but the weights are on the CPU, the run is marked `silent_cpu_fallback: true`, and speed and memory figures are labelled as CPU.

CPU-only models stay in the benchmark, but every model, on any backend, has the same **20-minute generation limit** for the full run. The clock starts after the model has loaded and stops when the last clip is written. Setup, downloads and loading are not counted. They have their own separate time limit, there only to catch hangs. The smoke test (Gate 1) measures speed first. If the projected full run is over 20 minutes, `cvt run` is skipped and the model is recorded as `TIMEBOX_EXCEEDED` (projected), so no time is wasted.

**4. The job and result contract.**

```text
job.json
  benchmark_version: "es-DO_v1"
  model_id, backend, seeds: [0,1,2]
  reference: { wav: <path>, transcript: <text>, seconds: 6|10|20 }
  sentences: [ { id, text } ... ]
  output_dir: <path under CVT_DATA_DIR\artifacts>
  timeout_per_sentence_s, settings: { ...from model.yaml }

result.json
  status: ok | partial | failed
  reason_code: null | INSTALL_FAILED | CUDA_ONLY_DEP:<pkg> | OOM | ...
  backend_requested, device_actual, silent_cpu_fallback
  load_seconds, per_clip: [ { sentence_id, seed, wav, seconds_audio, seconds_compute } ]
  rtf_median (excluding one warm-up), peak_vram_mb (or null), peak_ram_mb
  error_excerpt (username replaced by <HOME>)
  versions: { python, torch, torch_hip, model_commit, hf_revision, weight_sha256 }
```

**VRAM and RAM.** The orchestrator measures peak VRAM from outside the model process, about 10 times a second, using the Windows "GPU Process Memory, Dedicated Usage" performance counter. This works the same way for every backend. It measures RAM with psutil. If a value can't be read, it is stored as `null`, not guessed.

**5. Recording sets** (`cvt record`). All sets are recorded in one session with the same mic, position and gain. They never overlap, and a script checks this.

| Set | Content | Used for |
| --- | --- | --- |
| A | A 60 s read passage, cut into 6 s, 10 s, 20 s and 60 s clips with exact transcripts | 6/10/20 s go to every model (each uses the longest it accepts). 60 s is used for the Phase 1.5 `ref-long` variant |
| B | About 10 held-out sentences | Timbre ceiling; never given to models |
| C | Every sentence in `es-DO_v1` read by the author | The "real twin" for words, timbre, accent markers, and as hidden references in rating |
| D | 1–3 minutes of spontaneous speech | Phase 1.5 `ref-spont` reference (cut to the model's longest accepted length, with an exact transcript typed by the author); naturalness baseline |
| E | Training speech (length is an Open Question) | Phase 2 only |

Recording spec:
- 48 kHz, 24-bit, mono
- peaks around −12 to −6 dBFS
- 5 s of room tone per set
- no denoising by default; a denoised reference is only ever a declared, separate variant

**6. Audio normalization**, before any scoring or rating. One versioned step runs on every clip, real ones included:
- resample with soxr (16 kHz mono for the scorers; 48 kHz for listening)
- loudness to −23 LUFS (pyloudnorm)
- trim leading and trailing silence

Only these normalized copies are scored and played.

**7. Scoring environment** (`envs/_scoring`, locked; the versions are part of `benchmark_version`):

**Timbre.**
- Cosine similarity from two speaker encoders, SpeechBrain ECAPA and WavLM-base-plus-sv, both run on the CPU.
- Each clip is compared with the set B recordings.
- Anchors per encoder:
  - **Ceiling:** the average similarity of set B clips to each other.
  - **Floor:** the average similarity of set B to a fixed list of 20 other Spanish-speaking voices: the 20 speakers of the Multilingual LibriSpeech Spanish test split (CC-BY-4.0), 3 utterances each. This list is downloaded by `cvt setup _scoring`, and its IDs are pinned in `eval/anchors/timbre_floor.tsv`. (Mozilla Common Voice, the first choice, has left Hugging Face and needs an account.)
- Score = 100 × clamp((s − floor) / (ceiling − floor), 0, 1), averaged over the two encoders.

**Words.**
- Whisper large-v3 via faster-whisper, int8 on the CPU, with `language="es"`, temperature 0 and beam size 5.
- Both the model's clip and the author's set C twin are transcribed.
- Both transcripts and the reference text go through the same Spanish cleanup:
  - lower case, no punctuation, no accent marks
  - then an accent-tolerant step: drop word-final "s", treat syllable-final "r" and "l" as the same, drop "d" between vowels
- d = WER(model) − WER(real) per sentence.
- Score = 100 × clamp(1 − d / 0.5, 0, 1). Matching the author's own error rate scores 100; 50 points worse scores 0.
- Raw WER and CER are also stored for both.

**Accent.**
- The main score is the blind human rating, mapped 1→0, 2→25, 3→50, 4→75, 5→100. The scale:
  - 1 = Spain or Mexico
  - 2 = generic Latin American
  - 3 = Caribbean but not Dominican
  - 4 = mostly Dominican, with slips
  - 5 = sounds like me
- **Automatic marker check** (reported, not in Overall): the share of the author's own Caribbean features that the clip reproduces. The markers are the "th" sound in z/c, syllable-final "s" weakening, the syllable-final "r"/"l" swap, syllable-final "n", and dropped "d" between vowels. They are measured with a wav2vec2 phoneme recognizer. Only markers where the author's real twin sounds Caribbean count, so standard pronunciation the author happens to share earns nothing. If the recognizer finds fewer than 20 such features in the author's set C, the check is turned off and the README says why.

**Naturalness.**
- The main score is the blind human rating, mapped the same way.
- **UTMOS22** (SpeechMOS) is reported as a secondary number, relative to the author's real recordings. It is not part of Overall.

**Overall.**
- The average of the four 0–100 scores, shown with one decimal.
- Shown only when all four exist. Otherwise the cell says "not run" or "n/a".
- Ties are broken by the accent score.

**8. Blind rating page** (`cvt rate`):
- A plain HTML page served by Python's built-in web server from the `cvt` environment, on `127.0.0.1` only. No extra dependency.
- Each session draws a random sample of clips:
  - about 8 sentences per model, seed 0
  - set C real clips as hidden references
  - one low anchor: a real clip cut to telephone quality (3.5 kHz)
  - about 10% repeats
  
  Clip names are random IDs.
- The order seed and the ID-to-model key go in `CVT_DATA_DIR\ratings\key.json`.
- Each click appends a row to `ratings\<session>.csv` (session, time, clip ID, rater ID, dimension, score, broken flag).
- Accent and naturalness are rated in separate sessions.
- The page warns if a session runs past 30 minutes.
- `cvt reveal` joins ratings to models and writes per-model averages, spread, and the rater's repeat consistency to `results/.../ratings.json`. Only the aggregates are committed.

**9. Results and README generation.**
- `results/<benchmark_version>/<id>/` holds `status.json`, `run.json`, `scores.json` and `ratings.json`. Each has a `schema_version`. None holds audio, file paths or usernames.
- `cvt report` reads them and rewrites three blocks in `README.md`, between `<!-- cvt:results -->`, `<!-- cvt:excluded -->` and `<!-- cvt:system -->` markers. The main table's columns are:
  - rank, model, status, Overall ↑
  - Timbre ↑, Words ↑, Accent ↑, Natural ↑
  - backend, speed (RTF ↓), peak VRAM
  - licence, fine-tuned flag
- It refuses to mix results from different `benchmark_version`s in one table.
- `docs/RESULTS.md` gets the raw sub-scores and spreads.
- `benchmark_version` changes when the sentence set, reference clips, normalization, or scorer versions change. Changing it means re-running.

**10. Phase 1.5: cheap accent variants.**

Variants are declared in `eval/variants.yaml`. Each one changes only the job's inputs, never model code or settings:

| Variant | Changes | Skipped when |
| --- | --- | --- |
| `ref-long` | Reference = set A 60 s clip, or the longest the model accepts if over 20 s | The model accepts 20 s or less (`n/a`) |
| `ref-spont` | Reference = set D clip cut to the model's longest accepted length (at most 60 s) | Never |
| `text-respelled` | Sentence text = `eval/sentences/es-DO_v1_respelled.tsv` (same IDs, Dominican pronunciation spelling, e.g. "lo' mihmo'") | Never |

- **Which models:** `cvt variants --pick` selects the top 3 Phase 1 models by Accent score (ties broken by Overall), plus `voxcpm2` if it completed Phase 1 and is not already picked.
- **Scoring:** a variant is scored exactly like its base model, against the same set B and set C recordings. For `text-respelled`, Words is scored against the *standard* sentence text, so a variant that only spells differently is not rewarded.
- **Rating:** variants enter an accent rating session together with their base clips. Naturalness is rated too, so a respelling that makes speech robotic shows up.
- **Rows:** each variant is a row `<id>@<variant>` under its base model, with deltas per KPI.
- **Decision rule:** if a variant raises Accent by 25 points or more without lowering Words or Timbre by more than 10, the README flags it as "accent improved without fine-tuning". Phase 2 still runs on every survivor, as decided. The flag only tells the reader that a cheaper fix exists.

**11. Phase 2: fine-tuning.**

`cvt ft-smoke <id>`:
- runs the model's *upstream* training script, unchanged, in the model's environment
- uses a small slice of set E for about 50 steps
- passes if the loss falls, a checkpoint saves and reloads, and the reloaded model generates audio

If no upstream training code exists, the result is `FT_NO_TRAINING_CODE`. Other failures get:
- `FT_CUDA_ONLY_DEP:<pkg>`
- `FT_OOM`
- `FT_FAILED`
- `FT_TIMEBOX_EXCEEDED`

`cvt finetune <id>`:
- trains on all of set E with settings declared in `model.yaml`: steps, learning rate, checkpoint-selection rule
- saves to `CVT_DATA_DIR\checkpoints\`
- then runs the normal `run`, `score` and `rate` steps as model `<id>+ft-es-DO-v1`

The README shows the change per KPI from the base row.

**12. Privacy guard.**
- `CVT_DATA_DIR` is required. `cvt` refuses to write private data inside the repo folder.
- `.gitignore` blocks audio, weights and archive extensions, plus a `data/` folder, as a second line of defence.
- `.githooks/pre-commit` (enabled by `cvt doctor` with `git config core.hooksPath .githooks`) rejects:
  - audio, weight, embedding and archive file types
  - files over 1 MB
  - any staged text containing the real Windows home path
- All committed logs and results replace the home path with `<HOME>` and the repo path with `<REPO>`.

**13. Logging.**
- Each stage (`setup`, `download`, `load`, `synthesize`, `score`, `rate`, `finetune`) appends one JSON line to `CVT_DATA_DIR\logs\<id>.jsonl`. Each line holds the time, model, backend, status, reason code, exception class, and the path to the full traceback.
- The `status.json` committed to the repo holds the cleaned summary.

**14. Windows setup**, documented and checked by `cvt doctor`:
- Environments, caches (`HF_HOME`, `TORCH_HOME`, `UV_CACHE_DIR`) and data live under `E:\cvt`. That path has no spaces; `C:\Users\<username>` does, and spaces break some build scripts.
- Long paths and Developer Mode are switched on (Hugging Face cache uses symlinks).
- uv, ffmpeg, espeak-ng and Git are installed system-wide, and their versions are recorded.
- Downloads use a pinned `revision`. Runs use `HF_HUB_OFFLINE=1`.
- Budget 300–500 GB, with `cvt clean <id>` for excluded models.

## Alternatives Considered

### Alternative A: Closed or paid cloning services (ElevenLabs and similar)

*   **Pros**: Often better quality and accent control. No local setup or GPU problems.
*   **Cons**: Not open source. Voice data is uploaded to a third party. Results depend on a service that can change without notice. Can't be fine-tuned locally.
*   **Reason for Rejection**: Rejected by author: the project compares open-source models only.

### Alternative B: WSL2, Docker or Linux for better AMD/ROCm support

*   **Pros**: ROCm on Linux is more mature than on Windows. Many models assume Linux, so more would run, and probably faster.
*   **Cons**: A second operating system layer to set up and maintain. Results would no longer describe the author's actual Windows setup.
*   **Reason for Rejection**: Rejected by author: native Windows only.

### Alternative C: Rent a cloud GPU when fine-tuning fails locally

*   **Pros**: NVIDIA GPUs run every model's training code unchanged, so Phase 2 would almost certainly produce fine-tuned models.
*   **Cons**: Voice data leaves the PC. It costs money. It breaks the claim that results describe this PC.
*   **Reason for Rejection**: Rejected by author: if fine-tuning doesn't work on this PC, the result says "it can't be done on this PC."

### Alternative D: Rely on public leaderboards (TTS Arena and similar)

*   **Pros**: No work. Many listeners. Covers many models.
*   **Cons**: Mostly English, with generic voices, on NVIDIA/Linux hardware. Says nothing about cloning the author's voice or a Dominican accent.
*   **Reason for Rejection**: Rejected by author: it cannot answer the project's question. Leaderboards may still be used to break ties when reading model cards at Gate 0.

### Alternative E: Benchmark all 21 models fully, the same way

*   **Pros**: Simple to explain. No judgement calls on which models get tested.
*   **Cons**: At 0.5–2 days of setup per model on this hardware, 3–8 weeks pass before any result. Much of that time goes on models that don't support Spanish.
*   **Reason for Rejection**: Rejected in favour of the Gate 0 → Gate 1 → Gate 2 funnel. Every model still gets a recorded status, so nothing is hidden.

### Alternative F: Remove models that can't use the GPU

*   **Pros**: Faster runs. A smaller table.
*   **Cons**: The device changes speed, not output quality, so this would drop models for the wrong reason.
*   **Reason for Rejection**: Rejected by author: CPU-only models stay, with the device and speed documented. But every model must generate its full run within 20 minutes, not counting setup, download and loading. Accepted cost: most large models that only run on the CPU will be stopped with `TIMEBOX_EXCEEDED`.

### Alternative G: Fine-tune only the top one or two Phase 1 models

*   **Pros**: Much less Phase 2 work.
*   **Cons**: A model that ranks lower zero-shot may improve the most with training, and that would go unseen.
*   **Reason for Rejection**: Rejected by author: every survivor that can train on this PC is fine-tuned. The others keep their base configuration, with the reason documented. A time limit per model keeps this bounded.

### Alternative H: Plain average of raw KPI values as "accuracy"

*   **Pros**: Easy to compute and explain.
*   **Cons**: The raw values use different scales (0–1, 0–100%, 1–5) and directions (lower WER is better), so the average means nothing. Scaling against the other models instead would change everyone's score whenever a model is added.
*   **Reason for Rejection**: Replaced by four scores mapped to 0–100 with fixed anchors, averaged into "Overall". The author kept the plain average of those scores, rather than pass/fail checks plus ranking by accent first.

### Alternative I: Words score as a ratio to the author's own error rate

*   **Pros**: Easy to read, for example "2× the author's errors".
*   **Cons**: The author's own Whisper error rate on clean read speech may be close to 0, which makes the ratio blow up or divide by zero.
*   **Reason for Rejection**: Replaced by the difference in error rate per sentence, with a 50-point cap.

### Alternative J: Automatic accent classifier as the main accent score

*   **Pros**: Repeatable, with no rater bias or fatigue.
*   **Cons**: No known open tool separates Dominican from Cuban or other Caribbean Spanish. Off-the-shelf classifiers group Caribbean accents together.
*   **Reason for Rejection**: The author's blind rating is the main accent score. A phoneme-marker check against the real twin is reported alongside it, not in Overall.

### Alternative K: conda environments, or uv plus conda

*   **Pros**: conda is already installed and can install non-Python tools. A mixed setup covers models that need conda-forge packages.
*   **Cons**: conda keeps a full copy of PyTorch (~4–6 GB) in each environment and its locks are less exact. The mixed setup means two setup paths and two lock formats to maintain.
*   **Reason for Rejection**: Rejected by author: uv for every model. ffmpeg and espeak-ng are installed once, system-wide. A model that needs a conda-only package is excluded with `INSTALL_FAILED`.

### Alternative L: Small declared patches, or community Windows/AMD forks

*   **Pros**: More models would survive on AMD/Windows. Forks reuse porting work others have done.
*   **Cons**: Patches must be maintained and could change output quality. Forks may lag, differ from the official release, or disappear. Results would then describe modified code, not what a normal user gets.
*   **Reason for Rejection**: Rejected by author: upstream code runs as published. The project only chooses the PyTorch build and settings the model already offers. Accepted cost: more exclusions, possibly including XTTS-v2, whose original package is archived.

### Alternative M: Import every model into one Python process

*   **Pros**: Simpler code. No job and result files.
*   **Cons**: The models need conflicting Python, PyTorch and library versions, so they cannot share one environment. One crash or driver hang would take down the whole run.
*   **Reason for Rejection**: Rejected: each model runs as a separate process in its own environment, connected only by job and result files.

### Alternative N: Gradio for the blind-rating page

*   **Pros**: Fast to build. Has audio widgets.
*   **Cons**: A large extra dependency. Its default settings can open a public share link, which would be a privacy risk.
*   **Reason for Rejection**: Replaced by a plain HTML page served by Python's built-in web server on `127.0.0.1` only. This was a choice made while drafting, and the author can override it.

### Alternative O: Keep recordings in the repo, hidden by `.gitignore`

*   **Pros**: Simpler paths.
*   **Cons**: One mistaken `git add -f`, or an edited `.gitignore`, publishes the author's voice permanently.
*   **Reason for Rejection**: Private data lives outside the repo under `CVT_DATA_DIR`. `.gitignore` and a pre-commit hook are the second and third lines of defence.

### Alternative P: Upload clips to Hugging Face Spaces for quick checks

*   **Pros**: Zero-shot accent could be checked in an afternoon, with no local installs.
*   **Cons**: The author's voice goes to third-party servers. The results don't describe this PC.
*   **Reason for Rejection**: Rejected by author: no voice uploads to third-party services. Gate 0 relies only on model cards.

--------------------------------------------------------------------------------

## Non-Functional Requirements

*   **Privacy (critical):** the author's voice is biometric data. Three layers protect it:
    1.  Private data lives outside the repo (`CVT_DATA_DIR`), and `cvt` refuses to write it inside the repo.
    2.  `.gitignore` blocks audio, weights and archive extensions.
    3.  A pre-commit hook rejects audio, weights, embeddings, archives, files over 1 MB, and the Windows home path.
    
    Fine-tuned checkpoints and speaker embeddings count as voice data. The rating page listens on `127.0.0.1` only.
*   **Time:**
    - 20 minutes of generation per model for the full run.
    - 2 hours of compute for the fine-tuning smoke test, and 24 hours for a full fine-tune.
    - A hang timeout for setup (2 h) and model loading (30 min).
    - Models run one at a time on the single GPU.
*   **Disk:** 300–500 GB under `E:\cvt`. uv's shared cache stores identical PyTorch wheels once. `cvt clean <id>` frees an excluded model's environment and weights.
*   **Reproducibility:**
    - Every committed result records the versions of Windows, the driver, ROCm/PyTorch, Python, uv, ffmpeg and espeak-ng, plus the model commit, Hugging Face revision, weight hashes, data hashes, seeds and backend.
    - The README generator refuses to mix `benchmark_version`s in one table.
    - Re-running scoring on stored clips must reproduce `scores.json` to 0.1 point. GPU generation is not guaranteed to be bit-identical, so only scoring has this tolerance.
*   **Rollout and rollback:** there is no production system. A bad result is fixed by deleting `results/<version>/<id>/` and re-running. A change to sentences, reference clips, normalization or scorers creates a new `benchmark_version`, and old results stay in place.

--------------------------------------------------------------------------------

### Additional Resources

*   `concepts_brief.md`: the brainstorm brief and the Goldfish review findings this design is based on.
*   Model cards and repositories of the 21 candidates, read at Gate 0. Links are recorded per model in `models/<id>/model.yaml`.
*   Multilingual LibriSpeech (Spanish test split, CC-BY-4.0): source of the 20 "other speaker" voices that set the timbre floor.

### Future Improvements

*   **More Phase 1.5 variants:** phoneme input, or written accent instructions, for models that accept them.
*   **Extra raters:** 2–3 Dominican friends or family, reported as a separate column (`rater_id` already exists).
*   **More dialects or speakers:** a new `benchmark_version` with its own sentence set, for example `es-PR_v1`.
*   **A re-check after driver or ROCm updates,** re-running every model's smoke test to see whether an excluded model now runs.

--------------------------------------------------------------------------------

## Detailed Implementation Plan

### Decided values

| Item | Value |
| --- | --- |
| Generation limit, full run (Gate 2) | 20 min per model, generation only. Over the limit means stop, `TIMEBOX_EXCEEDED`, next model |
| Projection skip | If the Gate 1 speed projects a full run over 20 min, skip `run`; record `TIMEBOX_EXCEEDED` (projected) |
| Hang limits | `setup` 2 h, model load 30 min, single sentence 5 min |
| Fine-tuning limits | `ft-smoke` 2 h of compute (about 50 steps); `finetune` 24 h of compute |
| Seeds | `[0, 1, 2]` for Gate 2; `[0]` for Gate 1 and rating |
| Sentences | `es-DO_v1`: 25 sentences, 5–15 s each when read |
| Reference clips (set A) | 6 s, 10 s and 20 s for Phase 1 (each model uses the longest it accepts); 60 s for `ref-long` |
| Phase 1.5 | Top 3 by Accent + VoxCPM2; variants `ref-long`, `ref-spont`, `text-respelled`; same limits and seeds as Phase 1 |
| Training recording (set E) | 60 min of read speech |
| Spanish rule | Official model-card support only. Community Spanish *weights* that load with official code get a separate row (`<id>-es`) |
| Licences | Non-commercial allowed. The README shows a licence column |
| Raters | Author only (`rater_id = "author"`) |
| Third-party uploads | None |
| README language | English, with a short Spanish summary at the top |
| Project licence | MIT for the project's own code. It does not cover any model |
| Python | `cvt` and scoring on 3.12. Each model uses the version in its `model.yaml` |

### Implementation order

1.  Repo skeleton, privacy guard and `cvt doctor`. **Stop here if no backend works.** `doctor` must show at least `cpu` working, and must show whether `rocm` works.
2.  Sentence set, prompts and `cvt record`. The author records sets A–D. Set E is recorded only before Phase 2.
3.  `model.yaml` for all 21 models, and `cvt desk` (Gate 0).
4.  Runner, adapter library, and the `_dummy` test model. Then the adapters for Gate 0 survivors, with `setup` and `smoke` (Gate 1).
5.  Scoring environment and `cvt score`.
6.  `cvt run` (Gate 2) for the survivors.
7.  The rating page, `cvt rate` and `cvt reveal`.
8.  `cvt report` and the README.
9.  Phase 1.5: the respelled sentence file, `eval/variants.yaml`, `cvt variants --pick` and `cvt variant`. Then run, score and rate the variants.
10. Phase 2: record set E, then `ft-smoke` and `finetune`.

### Target Files to Create/Modify

All paths are relative to the repo root `E:\Projects\IA\clone-voice-tester\`. `E:\cvt\` is created at run time and is not part of the codebase.

#### Repository root

##### 1. `README.md` (Create)

*   **Type / Scope**: Project documentation, partly generated.
*   **Proposed Changes**:
    - A short Spanish summary at the top.
    - A scope box: one speaker, one rater who is also the speaker, es-DO only, one PC (specs), consumer mic, results not general.
    - Quick start, a link to `docs/SETUP_WINDOWS.md`, and the `cvt` command list.
    - Three generated blocks between markers: `<!-- cvt:results:start/end -->`, `<!-- cvt:excluded:start/end -->` and `<!-- cvt:system:start/end -->`.
    - A legend for ↑/↓, "not run" and "n/a", and the reason codes.
    - Links to `docs/METHODOLOGY.md` and `docs/RESULTS.md`.
    
    Why: the author chose the README table as the place for results.

##### 2. `LICENSE` (Create)

*   **Type / Scope**: Licence text.
*   **Proposed Changes**: The MIT licence for the project's own code, plus a note that each model keeps its own licence. Why: a public repo needs a licence, and model licences must not be implied.

##### 3. `.gitignore` (Create)

*   **Type / Scope**: Git configuration.
*   **Proposed Changes**: Ignores:
    - audio: `*.wav *.flac *.mp3 *.ogg *.m4a *.opus`
    - weights and embeddings: `*.pt *.pth *.ckpt *.safetensors *.bin *.onnx *.npy *.npz`
    - archives: `*.zip *.tar *.gz *.7z`
    - folders: `.venv/`, `data/`, `artifacts/`, `checkpoints/`, `__pycache__/`, `*.log`
    
    Why: the second line of privacy defence.

##### 4. `.githooks/pre-commit` (Create)

*   **Type / Scope**: Git hook (shell script; Git for Windows runs it with its own `sh`).
*   **Proposed Changes**: Runs `uv run --project harness python -m cvt privacy-check --staged` and blocks the commit on failure. `cvt doctor` enables it with `git config core.hooksPath .githooks`. Why: enforces privacy even when `.gitignore` is bypassed (`git add -f`).

##### 5. `.python-version` (Create)

*   **Type / Scope**: uv configuration.
*   **Proposed Changes**: `3.12`. Why: pins the Python version for `cvt` and scoring, independent of the system's Python 3.13.

##### 6. `CLAUDE.md` (Modify)

*   **Type / Scope**: Agent instructions (currently empty).
*   **Proposed Changes**: Short project rules for coding agents:
    - never write audio or weights inside the repo
    - never import model code in `harness/`
    - upstream model code is never patched
    - results are generated, never hand-edited
    - run the tests in `harness/` and `scoring/` before committing
    
    Why: keeps future automated edits within the design's rules.

#### Harness: the `cvt` tool (`harness/`)

##### 7. `harness/pyproject.toml` and `harness/uv.lock` (Create)

*   **Type / Scope**: Package definition and lock.
*   **Proposed Changes**:
    - Package `cvt`, Python 3.12, entry point `cvt = cvt.cli:main`.
    - Dependencies: `typer`, `pyyaml`, `jsonschema`, `psutil`, `pywin32` (Windows performance counters), `sounddevice` and `soundfile` (recording), `numpy`.
    - Dev dependencies: `pytest`, `pytest-cov`, `ruff`.
    - No PyTorch: the main tool never loads a model.

##### 8. `harness/cvt/__init__.py`, `harness/cvt/__main__.py` (Create)

*   **Type / Scope**: Package entry.
*   **Proposed Changes**: The version string, and `python -m cvt` calling `cli.main`.

##### 9. `harness/cvt/cli.py` (Create)

*   **Type / Scope**: Command-line interface.
*   **Proposed Changes**: Subcommands mapped to the modules below:
    - `doctor`, `record --set {A,B,C,D,E}`, `record --cut-reference`, `desk`
    - `setup <id> [--backend]`, `smoke <id>`, `run <id>`
    - `score <id>|--all`, `rate --dimension {accent,natural}`, `reveal`, `report`
    - `variants --pick`, `variant <id> --name <variant>`
    - `ft-smoke <id>`, `finetune <id>`, `clean <id>`, `privacy-check [--staged]`
    
    Every command exits non-zero on failure, with a one-line reason.

##### 10. `harness/cvt/config.py` (Create)

*   **Type / Scope**: Settings and paths.
*   **Proposed Changes**:
    - Reads `CVT_DATA_DIR`. It must be set, must exist, and must not be inside the repo; otherwise stop with an error.
    - Derives the paths `data/recordings/<set>`, `envs/<id>-<backend>`, `envs/_scoring`, `cache/{hf,torch,uv}`, `artifacts/<version>/<id>`, `ratings/`, `checkpoints/` and `logs/`.
    - Sets `HF_HOME`, `TORCH_HOME` and `UV_CACHE_DIR` for child processes.
    - Loads the decided values (limits, seeds, reference lengths, benchmark version) from `eval/benchmark.yaml`.

##### 11. `harness/cvt/doctor.py` (Create)

*   **Type / Scope**: System check (CUJ 1).
*   **Proposed Changes**:
    - Collects versions: Windows build, GPU name and driver (WMI), uv, ffmpeg, espeak-ng, Git.
    - Creates a throwaway probe environment per backend (`rocm` with AMD's Windows PyTorch wheel, `cpu`, `directml` with `onnxruntime-directml`). In each, it runs a probe script: fp32, fp16 and bf16 matmul plus a conv1d, then reports the device name, the gfx architecture where available, and pass or fail.
    - Checks that long paths are enabled and `CVT_DATA_DIR` has no spaces, and checks the git hook path (it sets the hook path if missing).
    - Writes `results/system/doctor.json` with the home path cleaned out.

##### 12. `harness/cvt/record.py` (Create)

*   **Type / Scope**: Guided recording (CUJ 2).
*   **Proposed Changes**:
    - Reads prompts from `eval/prompts/<set>.tsv`, or from `eval/sentences/es-DO_v1.tsv` for set C.
    - For each prompt: shows the text, records with `sounddevice` at 48 kHz/24-bit mono (WASAPI), shows the peak dBFS, then keep / redo / skip.
    - Records 5 s of room tone per set, and warns if the peak is above −3 dBFS or the noise floor is above −50 dBFS.
    - Writes WAV files and `manifest.json` (prompt ID, text, length, peak, noise estimate, SHA256) under `CVT_DATA_DIR\data\recordings\<set>\`.
    - Set A: one 60 s passage; `--cut-reference` then cuts 6, 10, 20 and 60 s clips at phrase boundaries the author picks, and stores the exact transcripts.
    - Set D: after recording, `--cut-reference --set D` cuts clips up to 60 s, and the author types the exact transcript of each.
    - After each set, fails if any audio hash appears in more than one set.

##### 13. `harness/cvt/models.py` (Create)

*   **Type / Scope**: Model registry.
*   **Proposed Changes**:
    - Finds `models/*/model.yaml`, skipping folders that start with `_` (except `_dummy` when tests ask for it).
    - Validates each file against `schemas/model.schema.json`.
    - Returns model records. IDs are kebab-case and never renamed.

##### 14. `harness/cvt/desk.py` (Create)

*   **Type / Scope**: Gate 0 (CUJ 3).
*   **Proposed Changes**: Applies these rules, in order, to each `model.yaml`:
    1.  `spanish.official == false` and not `community_weights_of` gives `NOT_SPANISH`.
    2.  `cloning.zero_shot == false` gives `NO_ZERO_SHOT_CLONING`.
    3.  `weights.available == false` gives `WEIGHTS_UNAVAILABLE`.
    4.  A `known_cuda_only_deps` entry with `required: true` gives `CUDA_ONLY_DEP:<pkg>`.
    5.  `windows_supported == false` gives `NO_WINDOWS`.
    6.  Otherwise the model is `candidate`.
    
    It writes `results/<version>/<id>/status.json` with the stage, status, reason code, the evidence quote, the model-card URL and the date checked.

##### 15. `harness/cvt/envs.py` (Create)

*   **Type / Scope**: Environment builder.
*   **Proposed Changes**: For `setup <id> --backend b`:
    - runs `uv venv --python <model.python> <CVT_DATA_DIR>\envs\<id>-<b>`, then installs from `models/<id>/backends/<b>/` (its `pyproject.toml` and `uv.lock`) with frozen locks
    - downloads weights with `huggingface_hub.snapshot_download(repo, revision=<pinned>)` inside that environment, and checks the SHA256 values in `model.yaml`
    - has a 2-hour limit; a failure is recorded as `INSTALL_FAILED` or `WEIGHTS_UNAVAILABLE`, with an error excerpt
    
    `clean <id>` deletes the environments and that model's Hugging Face cache entries.

##### 16. `harness/cvt/runner.py` (Create)

*   **Type / Scope**: Job runner (CUJ 4, the core of Gates 1 and 2).
*   **Proposed Changes**:
    - **Build the job:** writes `job.json` (schema `job.schema.json`) in the model's artifacts folder. For a Phase 1.5 variant, the reference clip or the sentence texts are swapped in from `eval/variants.yaml`, and output goes to `artifacts/<version>/<id>@<variant>/`.
    - **Start the model:** `<env>\Scripts\python.exe models\<id>\adapter.py --job <path>` as a child process, with `HF_HUB_OFFLINE=1` and its own process group.
    - **Progress:** the adapter writes events to a progress JSONL file: `loaded`, `clip_done`, `error`.
    - **Timers:** load (30 min), per sentence (5 min), and **generation total (20 min), started at the `loaded` event**. When a timer expires, the process tree is killed (`taskkill /T /F`) and the status becomes `TIMEBOX_EXCEEDED`.
    - **Crashes:** an exit with a Windows GPU driver reset (TDR) in the System event log during the run becomes `DRIVER_CRASH`.
    - **Backends:** tries the backends listed in `model.yaml`, in order. It moves to the next backend only on `CUDA_ONLY_DEP`, `INSTALL_FAILED`, `OOM` or `DRIVER_CRASH`, not on a timeout. A timeout on a faster backend means a slower one won't fit either.
    - **Gate 1 projection:** `smoke` runs 3 sentences with seed 0 and projects the full-run time as median RTF × (sum of set C sentence lengths × 3). Over 20 minutes gives `TIMEBOX_EXCEEDED (projected)`, and `run` refuses to start.
    - **Output:** merges the adapter's `result.json` with the monitor data into `results/<version>/<id>/run.json` (gate, backend requested and actual, `silent_cpu_fallback`, load time, median RTF after one warm-up clip, peak VRAM and RAM, clip count, versions), with paths cleaned.

##### 17. `harness/cvt/monitor.py` (Create)

*   **Type / Scope**: Resource monitor.
*   **Proposed Changes**:
    - A background thread polls the Windows PDH counter `\GPU Process Memory(pid_<PID>*)\Dedicated Usage` (via `win32pdh`) and the process tree's RSS (psutil) about 10 times a second. It returns the peaks.
    - A counter that is unavailable gives `null`.

##### 18. `harness/cvt/rate/server.py`, `harness/cvt/rate/static/index.html`, `harness/cvt/rate/static/rate.js` (Create)

*   **Type / Scope**: Local blind-rating page (CUJ 6).
*   **Proposed Changes**:
    - **Server:** `http.server` bound to `127.0.0.1` on a free port, opened in the browser.
    - **Building a session:**
      - for each fully run model: 8 fixed sentences, seed 0
      - the set C twins of those sentences, as hidden references
      - one low-anchor clip: a set C clip low-pass filtered at 3.5 kHz, made by the scoring environment
      - about 10% repeats
      - shuffled with a recorded seed
      - each clip served under a random 8-character ID from the normalized 48 kHz copies
    - **Answer key:** written to `ratings/key.json`.
    - **Page:** one clip at a time, with the anchored 1–5 scale text for the chosen dimension, a "broken / can't rate" button, progress, and a warning after 30 minutes.
    - **Saving:** each rating is POSTed and appended to `ratings/<session>.csv`. On restart, the session resumes from the CSV.

##### 19. `harness/cvt/reveal.py` (Create)

*   **Type / Scope**: Unblinding.
*   **Proposed Changes**:
    - Joins the ratings CSVs with `key.json`.
    - Per model and dimension: mean, standard deviation, count, broken rate, and the 0–100 mapped score (1→0 … 5→100).
    - Rater checks: agreement on repeated clips (mean absolute difference) and the mean score given to hidden real references.
    - Writes `results/<version>/<id>/ratings.json`, aggregates only, and `results/<version>/rater_checks.json`.

##### 20. `harness/cvt/report.py` (Create)

*   **Type / Scope**: README and results generator (CUJ 7).
*   **Proposed Changes**:
    - Reads `results/<version>/*/` and refuses to mix `benchmark_version`s in one table.
    - **Main table:** rank, model, status, Overall ↑, Timbre ↑, Words ↑, Accent ↑, Natural ↑, backend, RTF ↓, peak VRAM, licence, FT. Overall appears only when all four scores exist. Ties are broken by Accent. One decimal place.
    - **Variant rows (`<id>@<variant>`) and fine-tuned rows (`<id>+ft-...`):** shown under their base model, with deltas, plus the Phase 1.5 "accent improved without fine-tuning" flag.
    - **Excluded table:** model, stage, reason code, short evidence, date.
    - **System block:** taken from `doctor.json`.
    - **If Phase 2 ran and no model passed `ft-smoke`:** prints "Fine-tuning can't be done on this PC."
    - Rewrites only the content between markers, and writes `docs/RESULTS.md`.

##### 21. `harness/cvt/finetune.py` (Create)

*   **Type / Scope**: Phase 2 (CUJ 8).
*   **Proposed Changes**:
    - **`ft-smoke`:**
      - Fails with `FT_NO_TRAINING_CODE` if `finetune.available` is false.
      - Otherwise prepares training data in the format named by `finetune.data_format` (for example LJSpeech-style `metadata.csv` plus WAVs), from a 5-minute slice of set E.
      - Runs `finetune.entrypoint` from the upstream repo, unchanged, with `finetune.smoke_args` (about 50 steps).
      - Passes if the last logged loss is below the first (parsed with `finetune.loss_regex`), a checkpoint exists, and the adapter can load it and generate one clip.
      - 2-hour limit. Failure codes: `FT_CUDA_ONLY_DEP:<pkg>`, `FT_OOM`, `FT_FAILED`, `FT_TIMEBOX_EXCEEDED`.
    - **`finetune`:**
      - Full set E with `finetune.full_args`, 24-hour limit.
      - Picks the checkpoint by `finetune.select` (default: the last one).
      - Saves to `checkpoints/<id>+ft-es-DO-v1/`, then runs `run`, `score` and rating as that variant ID.
    - Writes `results/<version>/<id>/finetune.json`.

##### 22. `harness/cvt/privacy.py` (Create)

*   **Type / Scope**: Privacy guard.
*   **Proposed Changes**:
    - `clean_text(s)` replaces the real home path, `CVT_DATA_DIR` and the repo path with `<HOME>`, `<DATA>` and `<REPO>`. It is used by every writer of committed JSON.
    - `privacy-check --staged` lists staged files and fails on:
      - a blocked extension (same list as `.gitignore`)
      - size over 1 MB
      - text containing the home path or `CVT_DATA_DIR`
      - any JSON under `results/` with keys named `wav`, `path` or `embedding`

##### 23. `harness/cvt/logs.py` (Create)

*   **Type / Scope**: Logging.
*   **Proposed Changes**: Appends JSON lines to `<CVT_DATA_DIR>\logs\<id>.jsonl` with the fields time, stage, model, backend, status, reason code, exception class, and traceback file path. These logs are private and kept in full; only cleaned summaries go to `results/`.

##### 24. `harness/cvt/schemas/` (Create): `model.schema.json`, `job.schema.json`, `result.schema.json`, `status.schema.json`, `run.schema.json`, `scores.schema.json`, `ratings.schema.json`

*   **Type / Scope**: JSON Schemas, each with `schema_version`.
*   **Proposed Changes**: The data shapes from Technical Plan §4 and §9, plus `model.yaml`:
    - `id`, `name`, `licence`
    - `upstream {repo, commit}`, `weights {hf_id, revision, sha256[], available}`
    - `spanish {official, evidence_quote, card_url, checked}`
    - `cloning {zero_shot, max_ref_seconds, needs_ref_text}`
    - `windows_supported`, `known_cuda_only_deps[{pkg, required}]`
    - `python`, `backends[]`, `settings{}`
    - `finetune {available, entrypoint, data_format, smoke_args, full_args, loss_regex, select}`
    - `community_weights_of`
    
    Why: the job and result files are the only connection between `cvt` and the models, so their shape is fixed and checked.

##### 25. `harness/tests/` (Create): `test_desk.py`, `test_runner_timeouts.py`, `test_privacy.py`, `test_report.py`, `test_reveal.py`, `test_config.py`

*   **Type / Scope**: Unit and integration tests (pytest).
*   **Proposed Changes**:
    - **Gate 0:** each Gate 0 rule maps to its reason code.
    - **Runner and timeouts:** using `models/_dummy` with limits lowered for the test:
      - a normal run gives `ok`
      - a generation delay over the limit gives `TIMEBOX_EXCEEDED`, and no child process is left
      - a long load delay does not count against the generation limit
      - a projected-over-limit smoke run blocks `run`
    - **Privacy:** a staged `.wav`, a 2 MB file and a file containing the home path are each rejected; a clean JSON passes.
    - **Report:** fixed result fixtures produce a golden README block. A missing KPI gives an empty Overall. Mixed versions are refused.
    - **Reveal:** repeats and hidden references are computed on a fixture CSV.
    - **Config:** `CVT_DATA_DIR` inside the repo is refused.

#### Adapter library and models (`models/`)

##### 26. `models/_adapter_lib/cvt_adapter.py` and `models/_adapter_lib/pyproject.toml` (Create)

*   **Type / Scope**: A small helper package with no dependencies beyond the standard library, installed into every model environment as a local path dependency.
*   **Proposed Changes**: Functions to:
    - read and validate `job.json`
    - write progress events and `result.json`
    - set seeds (`random`, and `numpy` and `torch` if present)
    - report the device the weights actually sit on
    - map known exceptions to reason codes (out-of-memory errors to `OOM`; an `ImportError` naming flash_attn, deepspeed, triton, vllm, mamba_ssm or xformers to `CUDA_ONLY_DEP:<pkg>`)
    
    Why: keeps each adapter down to the calls that are specific to that model.

##### 27. `models/_template/` (Create): `model.yaml`, `adapter.py`, `backends/rocm/pyproject.toml`, `backends/cpu/pyproject.toml`, `README.md`

*   **Type / Scope**: Template for new models (CUJ 9).
*   **Proposed Changes**: A commented `model.yaml` with every field, an adapter skeleton using `cvt_adapter`, and backend project files showing how to pin AMD's ROCm PyTorch wheel versus the CPU wheel.

##### 28. `models/_dummy/` (Create): `model.yaml`, `adapter.py`, `backends/cpu/pyproject.toml`

*   **Type / Scope**: Test model.
*   **Proposed Changes**: It "clones" by writing a sine wave of the right length per sentence. Settings add a load delay or a generation delay. Why: tests the runner, scoring and report path end to end, without a GPU or real models.

##### 29. `models/<id>/model.yaml` for all 21 models (Create)

*   **Type / Scope**: Gate 0 records.
*   **Proposed Changes**: One file each for:
    - `breeze-tts-2`, `voxtral-tts`, `chatterbox`, `fish-speech`, `xtts-v2`
    - `f5-tts`, `openvoice-v2`, `zonos`, `cosyvoice2-0.5b`, `indextts-2`
    - `qwen3-tts`, `glm-tts`, `step-audio-editx`, `magpie-multilingual-357m`, `vibevoice`
    - `orpheus`, `dia`, `styletts2`, `bark`, `metavoice`, `voxcpm2`
    
    Each is filled from the model card on the day it is checked, with the language line quoted. For `fish-speech`, the exact release (Fish Speech 1.5 or Fish Audio S2) is pinned in `upstream` and named in `name`. Why: Goal 1, so every model gets a recorded status.

##### 30. `models/<id>/adapter.py` and `models/<id>/backends/<b>/{pyproject.toml,uv.lock}` (Create, Gate 0 survivors only)

*   **Type / Scope**: Per-model run code and locks.
*   **Proposed Changes**:
    - The adapter loads the model through its documented public API, with the job's reference clip and transcript, generates each sentence × seed, and writes WAV at the model's native sample rate (noted in `result.json`).
    - No upstream code changes and no monkey-patching.
    - `pyproject.toml` pins the upstream package (by Git commit if not on PyPI), the PyTorch build for that backend, and `cvt_adapter`.
    - Community Spanish weights get their own folder `models/<id>-es/`, with `community_weights_of: <id>`.

#### Scoring environment (`scoring/`)

##### 31. `scoring/pyproject.toml` and `scoring/uv.lock` (Create)

*   **Type / Scope**: Frozen scoring environment.
*   **Proposed Changes**: Python 3.12, CPU PyTorch, `faster-whisper`, `speechbrain`, `transformers`, `SpeechMOS`, `soxr`, `pyloudnorm`, `soundfile`, `jiwer`, `numpy`, `huggingface_hub`. Scorer model revisions are pinned in `eval/benchmark.yaml`. Why: every metric version is fixed per `benchmark_version`.

##### 32. `scoring/cvt_scoring/__main__.py` (Create)

*   **Type / Scope**: Scoring entry point, called by `cvt score` as a separate process.
*   **Proposed Changes**: Arguments `--model <id> --version <v>`. It:
    1.  normalizes clips
    2.  computes timbre, words, accent markers and naturalness
    3.  writes `results/<v>/<id>/scores.json`, with means, standard deviations, counts and the 0–100 scores
    
    It also offers:
    - `--prepare-anchors`: the timbre-floor embeddings and the low-anchor clip
    - `--self-check`: scores the author's real set C as if it were a model, to show the ceiling

##### 33. `scoring/cvt_scoring/normalize.py` (Create)

*   **Type / Scope**: Audio normalization.
*   **Proposed Changes**:
    - Mono, then trim leading and trailing silence (−40 dBFS threshold, 100 ms padding), then −23 LUFS, then soxr resampling to 16 kHz (scoring) and 48 kHz (rating).
    - Writes to `artifacts/<v>/<id>/norm16/` and `norm48/`.
    - The version string is part of `benchmark_version`.

##### 34. `scoring/cvt_scoring/timbre.py` (Create)

*   **Type / Scope**: Speaker similarity.
*   **Proposed Changes**:
    - ECAPA and WavLM-sv embeddings. Each clip's score is its mean cosine similarity to the set B embeddings.
    - **Ceiling:** the mean pairwise similarity within set B.
    - **Floor:** the mean similarity of set B to the 20 speakers in `eval/anchors/timbre_floor.tsv`.
    - Score = 100 × clamp((s − floor) / (ceiling − floor), 0, 1), averaged over the two encoders.
    - Embeddings are cached under `CVT_DATA_DIR` only.

##### 35. `scoring/cvt_scoring/text_norm.py` (Create)

*   **Type / Scope**: Spanish text normalization for WER.
*   **Proposed Changes**:
    - **Step 1:** lower case, remove punctuation, strip accent marks (ñ becomes n), and collapse spaces.
    - **Step 2 (accent-tolerant):** drop a word-final "s", turn a syllable-final "r" into "l", and drop a "d" between vowels.
    - Applied identically to the reference text and to both transcripts.
    - Its version string is part of `benchmark_version`.

##### 36. `scoring/cvt_scoring/words.py` (Create)

*   **Type / Scope**: Intelligibility.
*   **Proposed Changes**:
    - faster-whisper large-v3, int8 on the CPU, with `language="es"`, `temperature=0`, `beam_size=5`, and no previous-text conditioning.
    - Per sentence and seed: WER and CER for the clip and for its set C twin, d = WER_model − WER_real, and score = 100 × clamp(1 − d / 0.5, 0, 1).
    - Transcripts are stored privately; only numbers go to `scores.json`.

##### 37. `scoring/cvt_scoring/accent_markers.py` (Create)

*   **Type / Scope**: Automatic accent check (reported, not in Overall).
*   **Proposed Changes**:
    - For each sentence, `eval/sentences/es-DO_v1.tsv` lists marker positions: "th" sound for z/c, final -s, syllable-final r/l, and intervocalic -d-.
    - A wav2vec2 phoneme recognizer transcribes the clip and the twin. At each marker, the tool checks whether the clip's realization matches the twin's.
    - Score = percentage of markers that match.
    - **Score:** % of the author's Caribbean features (markers where the twin sounds Caribbean) that the clip also says the Caribbean way. The plain label match over all markers is stored beside it for reference.
    - **Self-check:** if the recognizer finds fewer than 20 Caribbean features in the author's own set C, the check is marked `disabled` with that reason.

##### 38. `scoring/cvt_scoring/naturalness.py` (Create)

*   **Type / Scope**: Automatic naturalness (reported, not in Overall).
*   **Proposed Changes**: UTMOS22 per clip; the per-model mean is reported beside the mean for the author's real set C clips.

##### 39. `scoring/tests/` (Create): `test_text_norm.py`, `test_words.py`, `test_timbre_math.py`, `test_normalize.py`

*   **Type / Scope**: Unit tests.
*   **Proposed Changes**:
    - The normalizer gives the same output for "los mismos" and "lo mimmo".
    - Words score: 100 at d ≤ 0, 50 at d = 0.25, 0 at d ≥ 0.5.
    - Timbre anchor and clamp maths.
    - A normalized test tone measures −23 ± 0.5 LUFS.

#### Evaluation data (`eval/`)

##### 40. `eval/benchmark.yaml` (Create)

*   **Type / Scope**: The benchmark's single version record.
*   **Proposed Changes**: Records:
    - `benchmark_version: es-DO_v1`
    - the SHA256 of the sentence file
    - reference clip lengths and seeds
    - limits (20 min generation, 30 min load, 5 min sentence, 2 h setup, 2 h ft-smoke, 24 h finetune)
    - normalization and text-normalizer versions
    - scorer model IDs and revisions
    - KPI anchors (WER cap 0.5, rating map)
    
    Any change here means a new `benchmark_version`.

##### 41. `eval/sentences/es-DO_v1.tsv` (Create)

*   **Type / Scope**: The test sentences.
*   **Proposed Changes**:
    - 25 rows with the columns `id`, `text`, `kind`, `markers`.
    - `kind` is neutral, Dominican vocabulary, numbers written out, question, exclamation, or marker-dense.
    - Written in standard Spanish spelling, so every model gets the same text.

##### 42. `eval/prompts/A_reference.tsv`, `B_heldout.tsv`, `D_spontaneous.tsv`, `E_training.tsv` (Create)

*   **Type / Scope**: Recording prompts.
*   **Proposed Changes**:
    - **A:** a 60 s passage, cut later into 6, 10, 20 and 60 s clips.
    - **B:** 10 sentences not in any other set.
    - **D:** 3 open questions to answer freely.
    - **E:** about 600 short sentences (about 60 min), from a public-domain Spanish source named in the file header. A test checks that E shares no sentence with `es-DO_v1` or B.

##### 43. `eval/anchors/timbre_floor.tsv` (Create)

*   **Type / Scope**: Timbre floor reference.
*   **Proposed Changes**: 60 Multilingual LibriSpeech (Spanish test split) utterance IDs, 3 from each of its 20 speakers, with the dataset revision in `eval/benchmark.yaml`. Downloaded into `CVT_DATA_DIR` by the scoring setup.

#### Results and docs

##### 44. `results/.gitkeep` (Create)

*   **Type / Scope**: Folder for committed score files.
*   **Proposed Changes**: Empty. `results/system/` and `results/es-DO_v1/<id>/` are filled by the tools.

##### 45. `docs/METHODOLOGY.md` (Create)

*   **Type / Scope**: Method documentation.
*   **Proposed Changes**: In order:
    1.  Hardware and software
    2.  Recording protocol
    3.  Sentence set
    4.  Gates and reason codes
    5.  The 20-minute rule
    6.  Each KPI's formula and anchors
    7.  The blind-rating protocol
    8.  Overall and missing values
    9.  Phase 2 procedure
    10. Limitations (one speaker, one rater who is also the speaker, no Dominican-vs-Cuban claim, Whisper bias)

##### 46. `docs/RESULTS.md` (Create, generated)

*   **Type / Scope**: Detailed results written by `cvt report`.
*   **Proposed Changes**: Every sub-score (both timbre encoders, raw WER/CER, rating mean, standard deviation and count, marker percentage, UTMOS) and the rater checks.

##### 47. `docs/SETUP_WINDOWS.md` (Create)

*   **Type / Scope**: Setup guide.
*   **Proposed Changes**:
    - Install the AMD Adrenalin driver, uv, ffmpeg, espeak-ng and Git.
    - Enable long paths and Developer Mode.
    - Set `CVT_DATA_DIR=E:\cvt` and `PHONEMIZER_ESPEAK_LIBRARY`.
    - Turn off Windows audio enhancements and Voice Clarity for the mic.
    - Run `cvt doctor`.

##### 48. `docs/ADDING_A_MODEL.md` (Create)

*   **Type / Scope**: Contributor guide (CUJ 9).
*   **Proposed Changes**:
    1.  Copy `models/_template`.
    2.  Fill `model.yaml` from the model card.
    3.  Run `cvt desk`.
    4.  Write the adapter against the public API only.
    5.  Lock the backends.
    6.  Run `setup`, `smoke`, `run`, `score`, `rate`, `report`.
    
    It also states that no patches or forks are allowed.

##### 49. `docs/RECORDING.md` (Create)

*   **Type / Scope**: Recording guide (CUJ 2).
*   **Proposed Changes**: Mic position (15–20 cm, pop filter), fixed gain, a quiet room (fans and AC off), one session for sets A–D, reading style, how to redo a take, and when to record set E.

##### 50. `docs/designs/clone-voice-tester.md` (Create)

*   **Type / Scope**: This design, once finalized.
*   **Proposed Changes**: The final copy of `design_draft.md`.

#### Phase 1.5 additions

##### 51. `harness/cvt/variants.py` (Create)

*   **Type / Scope**: Phase 1.5 (CUJ 11).
*   **Proposed Changes**:
    - `--pick`: reads `scores.json` and `ratings.json`, and writes the pick list to `results/<version>/phase15_picks.json`.
    - `variant <id> --name v`: builds the variant job from `eval/variants.yaml`. For a model whose limit is 20 s or less, `ref-long` is recorded as `n/a`. It then calls the normal runner, and the scoring and rating paths, with the ID `<id>@<v>`.
    - Writes `results/<version>/<id>@<v>/` with the same files as a model.

##### 52. `eval/variants.yaml` (Create)

*   **Type / Scope**: Variant declarations, part of `benchmark_version`.
*   **Proposed Changes**: Defines `ref-long` (set A 60 s clip), `ref-spont` (set D clip, at most 60 s), `text-respelled` (path to the respelled TSV), the pick rule (top 3 by Accent, plus `voxcpm2`), and the flag thresholds (+25 Accent, −10 Words or Timbre).

##### 53. `eval/sentences/es-DO_v1_respelled.tsv` (Create)

*   **Type / Scope**: The respelled test sentences.
*   **Proposed Changes**: The same 25 IDs as `es-DO_v1.tsv`, written the way the author pronounces them (dropped or aspirated "s" as an apostrophe or "h", "r" written as "l" where he says it that way, dropped "d"). **The author writes or checks every line,** since only he knows his own pronunciation.

##### 54. `harness/tests/test_variants.py` (Create)

*   **Type / Scope**: Unit tests.
*   **Proposed Changes**:
    - The pick rule on fixture scores: top 3 by Accent, plus VoxCPM2 added once.
    - `ref-long` is `n/a` for a model whose limit is 20 s or less.
    - A `text-respelled` job uses the respelled text, while scoring uses the standard text.
    - The flag is applied at +25 and not at +24.

### Verification Plan

*   **Build**: `uv sync --frozen` in `harness/` and `scoring/` succeeds on Windows 11. `uv run --project harness cvt --help` lists every command.
*   **Unit tests**: `uv run --project harness pytest harness/tests` and `uv run --project scoring pytest scoring/tests` pass.
*   **Static analysis**: `ruff check harness scoring models` reports no errors.
*   **Coverage**: 80%+ line coverage for `harness/cvt/{desk,runner,privacy,report,reveal,config}.py` and `scoring/cvt_scoring/{text_norm,words,timbre,normalize}.py`. Hardware modules (`doctor`, `record`, `monitor`) are checked by hand.
*   **End-to-end (no GPU)**: with `CVT_DATA_DIR` set to a temporary folder and `_dummy` as the only model:
    - `desk`, `setup`, `smoke`, `run`, `score`, `reveal` (with a fixture ratings CSV) and `report` all succeed
    - the README markers are filled
    - a commit passes the hook and contains no audio
*   **Privacy test**: force-add a `.wav` into the repo (`git add -f`). The commit is rejected.
*   **Time-limit test**: `_dummy` with a 25-minute generation delay, run with the real limit, is stopped at 20 minutes (± 10 s) and recorded as `TIMEBOX_EXCEEDED`. A 10-minute load delay in the same run is not counted.
*   **Hardware check (manual)**: `cvt doctor` on the author's PC reports the RX 9060 XT and whether `rocm` passes.
*   **Real-model check (manual)**: Gate 1 on the first Gate 0 survivor with a ROCm build produces 3 clips, a `run.json` with `device_actual`, and a VRAM peak that isn't null if ROCm was used.
*   **Phase 1.5 (end-to-end with `_dummy`)**: `variants --pick` on fixture results, then `variant _dummy --name text-respelled`, produces a `_dummy@text-respelled` row under `_dummy` in the README.
*   **Scoring sanity (manual)**: `score --self-check` on the author's set C gives Timbre near 100 and Words = 100. In a test rating session, the low-anchor clip gets the lowest rating.

--------------------------------------------------------------------------------

--------------------------------------------------------------------------------

## Implementation Notes (changes made while building)

*   **Data folder setting (step 1):** the private data folder is set per computer with `cvt init --data-dir <path>`, which writes `cvt.local.yaml` (git-ignored; `cvt.local.example.yaml` shows the format). The `CVT_DATA_DIR` environment variable still works and takes priority. The author's folder is `F:\cvt`.
*   **Privacy hook scope (step 1):** the hook blocks the Windows home path and username. The data folder and repo paths are still replaced with `<DATA>`/`<REPO>` in committed files, but they don't block a commit, because the documented example path identifies nobody.
*   **Project-local tools (step 1):** `cvt install-tools` installs espeak-ng 1.52.0 into `tools/` (git-ignored) from a pinned URL and sha256, using an MSI administrative install with no admin rights. `cvt` adds `tools/` to PATH and sets `ESPEAK_DATA_PATH` and `PHONEMIZER_ESPEAK_LIBRARY` for every child process.
*   **Set A (step 2):** recorded as 4 separate takes (about 6, 10, 20 and 60 s), each with its own exact transcript, instead of one passage cut later. This removes `record --cut-reference` and the need to type transcripts for set A.
*   **Set D transcripts (step 2):** typed (or drafted by Whisper and corrected by the author) when Phase 1.5 is built, not during recording.
*   **Sentence markers (step 2):** `es-DO_v1.tsv` lists markers as `word:type` (types `s_final`, `rl`, `d_inter`, `z_c`, `n_final`) rather than character positions. A test checks that every marker word appears in its sentence.
*   **Sentence count (step 2):** `es-DO_v1` has 28 sentences: the 25 planned, plus 3 short Dominican phrases the author asked for (S26 "¡Qué lo que, manito!" for KLK, S27 "Plátano maduro no vuelve a verde.", S28 "¡Los bobos son míos!"). Short phrases make the per-sentence Words score noisier, which is accepted. Abbreviations like "KLK" are written out, because models would read the letters and Whisper writes the words.
*   **Microphone (step 2):** `cvt record` uses the WASAPI entry of the Windows default microphone at 48 kHz unless `--device` is given, because the MME entry may resample silently.
- **Gate 0 (step 3, 2026-12-01).** `cvt desk` read the 21 model cards. Seven are candidates: chatterbox
  (Multilingual), f5-tts, fish-speech (pinned to S2 Pro), openvoice-v2, qwen3-tts (1.7B Base), voxcpm2 and
  xtts-v2. Decisions taken while filling `model.yaml`:
  - **f5-tts** uses the community Spanish checkpoint `jpgallegoar/F5-Spanish`, which upstream lists in its
    own `SHARED.md`. The code stays official and unchanged, so this uses `community_weights_of` rather than a
    fork. The official weights are zh/en only.
  - **orpheus** is the Canopy Labs `3b-es_it` research release (the base model is English only). It is
    excluded as `CUDA_ONLY_DEP:vllm`, because the only documented inference package runs on vLLM.
  - **voxtral-tts** is excluded as `NO_ZERO_SHOT_CLONING`: the open weights have 20 preset voices, and
    custom voices go through Mistral's hosted AI Studio.
  - **cosyvoice2-0.5b** and **indextts-2** are excluded as `NOT_SPANISH`, but their newer releases
    (Fun-CosyVoice 3.0, IndexTTS-2.5) list Spanish. Each can be added later as a new model folder.
  - `windows_supported: null` means the card says nothing about Windows, so Gate 1 decides. Only an explicit
    "Linux only" statement gives `NO_WINDOWS`.
  - Unquoted YAML dates are read as text, so `checked: 2026-12-01` works without quotes.
- **Runner and Gate 1 (step 4, 2026-12-02).**
  - `cvt_adapter` reaches model environments through `PYTHONPATH`, not as an installed path
    dependency, so the locks hold no machine-specific paths.
  - `cvt setup` builds the environment with `uv sync --frozen`. It then runs the adapter once in
    `--prefetch` mode while online, so each model downloads its own files. After that, runs are
    offline. The downloaded Hugging Face revision is written into `model.yaml`. An environment counts
    as built only when the `.cvt-setup-ok` marker exists, and a failed build is deleted.
  - ROCm PyTorch build settings live in `benchmark.yaml` under `backend_env`:
    - `TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1` (fused attention)
    - `MIOPEN_FIND_MODE=FAST`. Without it, MIOpen tunes kernels for every new audio length, and
      VoxCPM2 ran at RTF 6.5 instead of 0.92 on a cold cache.
  - The smoke test makes two passes over its 3 sentences (seeds 0 and 1). The speed comes from the
    second pass, and the median ignores a single slow clip.
  - AMD's Windows ROCm wheels exist for Python 3.10–3.13. uv locks with the Linux wheel's metadata,
    so every ROCm lock limits `triton` to Linux.
  - Some upstreams pin a torch version that has no ROCm Windows build: chatterbox (2.6.0) and
    fish-speech (2.8.0). Their locks override only torch and torchaudio, which is a PyTorch build
    choice. Code is unchanged.
  - Adapters leave with `os._exit` after writing `result.json`, because ROCm on Windows can hang on
    interpreter shutdown (seen with Qwen3-TTS). They run their `atexit` cleanup first: skipping it
    left fish-speech's server running with ~10 GB of RAM, and the next load crashed (0xC0000005).
    The runner kills a process still alive 30 s after its `done` event, without a failure code.
  - `cvt setup` downloads `weights.hf_id` itself with `huggingface_hub` and `hf_xet`, which resume an
    interrupted download. The model's own download once stalled for 2 hours on fish-speech's 11 GB.
    `weights.files` limits the download to the files the model uses.
  - An environment's ready marker records the hash of its `uv.lock`. A changed lock rebuilds it.
  - `cvt install-tools` also installs FFmpeg 9.0.2 as shared DLLs (gyan.dev build, sha256-checked).
    torchaudio 2.11 reads audio through torchcodec, which loads FFmpeg's DLLs; `ffmpeg.exe` alone is
    not enough.
  - Version constraints that stay inside the upstream's declared range are a build choice too:
    - xtts-v2: `transformers>=4.57,<5`. coqui-tts declares no upper bound, and transformers 5 breaks
      its GPT inference.
    - fish-speech: `tensorboard==2.20.0`, the version in upstream's own `uv.lock`. Newer tensorboard
      needs protobuf 6, which upstream caps below 6.
  - Re-running `cvt desk` keeps a later-stage status (smoke, run) unless the model is now excluded.
- **Blind rating (step 7, 2026-12-02).**
  - The 8 rated sentences are fixed in `eval/benchmark.yaml` (`rating_sentences`); the very short ones are
    left out. Session clips are copied under random ids, so a later run cannot change a session.
  - The low anchor is filtered in the harness with NumPy instead of in the scoring environment.
  - Repeats count only for the consistency check. Unfinished sessions stay blind.
- **Full run (step 6, 2026-12-02).**
  - `cvt run` starts on the backend that passed Gate 1 and refuses to replace an existing run without
    `--force`. A run with missing clips fails with the reason code `INCOMPLETE`.
  - `uv.lock` hashes in ready markers ignore line endings, which Git may rewrite on checkout.
  - S26 has 4 words, so one misheard or merged word can bring a clip's Words score to 0. The scorer is
    unchanged; Words averages include this effect.
- **Scoring (step 5, 2026-12-02).**
  - The scoring environment (`scoring/`, package `cvt_scoring`) is built in `envs/_scoring` by
    `cvt setup _scoring`, which also downloads every scorer at the revision pinned in
    `eval/benchmark.yaml` and embeds the floor voices once.
  - It uses torch/torchaudio 2.8 (CPU): SpeechBrain 1.0.3 still calls torchaudio APIs removed in 2.9.
  - The timbre floor uses Multilingual LibriSpeech (Spanish test split) instead of Common Voice, which
    has left Hugging Face. That split has exactly 20 speakers; 3 utterances (6-20 s) each are pinned.
  - Text normalization also drops a syllable-final "s" inside a word and collapses doubled consonants,
    so "lo mimmo" equals "los mismos". Numbers become words, so Whisper's "8:00" matches "ocho".
  - **Accent markers, changed by the author:** the 60% self-detection rule would have switched the check
    off. In careful reading the author says many marked sounds the standard way, and the recognizer
    found Caribbean features at 55 of 132 markers (42%). The plain "match with the twin" gave every
    model about 78% even though none dropped an "s". The check now scores the share of the author's
    own features that a clip reproduces. It stays on with at least 20 features. First result on the
    Gate 1 clips: the author's own recordings 100, Qwen3-TTS 33, XTTS-v2, VoxCPM2 and Chatterbox 0.
  - `s_final` and `n_final` markers mean syllable-final ("esta", "mismo", "cuanto"), as the sentence
    file uses them, not only word-final.
  - `cvt score --gate smoke` scores Gate 1 clips as a private preview. Only `run` (Gate 2) scores are
    published. `--self-check` scores the author's own set C and publishes it as `_self`, the ceiling.
  - New reason code `BACKEND_LIMIT:<feature>`: the backend's PyTorch build lacks a feature the model
    needs. It falls back to the next backend. AMD's Windows ROCm torch has no `torch.distributed`,
    which F5-TTS's vocoder imports.
  - **Exception to "PyTorch build only":** some environments add a dependency the upstream uses but
    does not declare. This changes no code:
    - `xtts-v2` adds `six` (coqui-tts 0.28.0 imports it).
    - `xtts-v2` and `fish-speech` add `torchcodec` (torchaudio 2.11 needs it to load audio).
  - `chatterbox` installs from GitHub at a pinned commit: the Multilingual V3 that the README documents
    is not on PyPI yet. `fish-speech` runs upstream's documented local API server from a checkout of
    the pinned commit, because its package only installs correctly in editable mode.
  - `openvoice-v2`: `INSTALL_FAILED` on both backends. Its pin `faster-whisper==0.9.0` needs `av` 10.x,
    which has only a source release; building it on Windows needs a C compiler and FFmpeg development
    libraries.
- **Phase 1.5 (step 9, done 2026-12-03).**
  - Picks: qwen3-tts, voxcpm2 and chatterbox.
  - `ref-long` is A4, used whole (84.5 s as recorded). It is n/a for chatterbox, whose own code keeps only
    the first 10 s of a reference. `ref-spont` is D1, used whole (54.5 s).
  - `ref-spont` refuses to run without a transcript checked by the author. `text-respelled` refuses to run
    until `author_checked: true` is set in `eval/variants.yaml`.
  - Variants are rated with `cvt rate --phase variants`, together with their base models. Accent and Natural
    changes are measured inside those sessions. Phase 1 ratings stay frozen.
  - The low anchor is now cut at 1000 Hz. The 3500 Hz cut barely changed the author's recordings, so the
    Phase 1 check failed.
  - Outcome: no variant reached the +25 Accent flag. Best: `qwen3-tts@ref-long`, +15.6. Accent repeat
    ratings differed by 0.89 points on the 1-5 scale (about 22 of 100), so this gain is not conclusive.
  - The low-anchor check failed again (rated 5 in both sessions). The clips were checked: the filter works.
    The likely cause is that a muffled real voice still sounds Dominican and human.

- **Phase 2 (step 10, 2026-12-03, in progress).**
  - Upstream training code stays unchanged (author's decision).
  - Probe, with weights discarded, on A1 and B01-B10: VoxCPM2 LoRA trained on CPU (50 steps, 3 min 48 s; it needs
    `dtype: float32` in a copy of its `config.json`). XTTS-v2 trained on ROCm (60 steps, 8 min 17 s). Both reloaded
    and generated audio. VoxCPM2 on ROCm fails (`torch.distributed` missing). Qwen3-TTS fails (`flash_attn` missing).
    No training code was found in the Chatterbox repository.
  - VoxCPM2 goes first: 1000 steps of 16 clips, about 19 h projected from the probe, checkpoint every 250 steps.
  - Set E is 600 original Dominican sentences (written for this project, style approved by the author), not a
    public-domain source: the Common Voice text (CC0) gave only 347 usable lines, many archaic or Castilian.

<!-- Provenance: Indicates initial structural drafting via EGM. -->

*Drafted with EGM*
