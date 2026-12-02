# Windows setup

Native Windows 11 only. No WSL, Docker or Linux.

## 1. Tools

| Tool | Why | Install |
| --- | --- | --- |
| AMD Adrenalin driver (recent) | GPU + ROCm for Windows | AMD website |
| uv | Python versions and per-model environments | `powershell -c "irm https://astral.sh/uv/install.ps1 \| iex"` |
| Git for Windows | Repo and privacy hook | `winget install Git.Git` |
| ffmpeg | Audio conversion | `winget install Gyan.FFmpeg` |
You don't need a system Python. uv downloads Python 3.12, which AMD's Windows ROCm wheels require.

**Project-local tools (like `npm install`).** espeak-ng (phonemes, needed by some models) is **not**
installed into Windows. From the repo folder, run:

```powershell
uv run --project harness cvt install-tools
```

This downloads the version pinned in `tools.yaml`, checks its sha256, and unpacks it into `tools/`, which
git ignores. It needs no administrator rights. `cvt` puts these tools on PATH and sets their variables
(`ESPEAK_DATA_PATH`, `PHONEMIZER_ESPEAK_LIBRARY`) for every model it runs.

## 2. Windows settings (run PowerShell as Administrator)

Turn on long paths (some model installs exceed 260 characters):

```powershell
New-ItemProperty -Path "HKLM:\SYSTEM\CurrentControlSet\Control\FileSystem" -Name LongPathsEnabled -Value 1 -PropertyType DWORD -Force
```

Turn on Developer Mode so the Hugging Face cache can use symlinks instead of copies: go to
Settings → System → For developers → Developer Mode.

## 3. Private data folder

This folder holds your recordings, generated audio, model environments, downloaded weights, ratings,
checkpoints and logs. Pick a folder **outside the repo**, with **no spaces**, on a drive with 300–500 GB
free. Then run this once from the repo folder:

```powershell
uv run --project harness cvt init --data-dir "F:\cvt"
```

This saves the folder in `cvt.local.yaml` at the repo root. That file belongs to this computer only and
is never committed (`cvt.local.example.yaml` shows its format). On another computer, run `cvt init` with
whatever folder suits that machine. For a one-off run, the `CVT_DATA_DIR` environment variable overrides
the file.

## 4. Microphone

In Settings → System → Sound → your microphone → Properties, turn off **Audio enhancements** and
**Voice Clarity**, along with any vendor noise suppression (AMD Noise Suppression, Realtek). They change
your voice before it is recorded.

## 5. Check

From the repo folder:

```powershell
git init                                                   # once, if this isn't a git repo yet
uv run --project harness cvt doctor                        # fast system check, turns on the privacy hook
uv run --project harness cvt doctor --probe-backends       # builds rocm/cpu/directml test environments
```

`--probe-backends` downloads several GB the first time. **If no backend passes, stop.** Nothing can run.
If only `cpu` passes, every model runs on the processor, and the 20-minute generation limit will exclude
most of them.

The AMD ROCm package index used for the RX 9060 XT (gfx1200) is set in `eval/benchmark.yaml`
(`probes.rocm.index`). Change it there if AMD moves it.
