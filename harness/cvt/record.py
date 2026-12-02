"""`cvt record`: guided recording in the terminal (audio-device side).

Each prompt: Enter to start, Enter to stop, then keep / redo / play / skip.
Kept takes are saved immediately, so a session can stop and resume anytime.
"""

from __future__ import annotations

import queue
import sys

import numpy as np

from cvt.recording import (
    ROOM_TONE_SECONDS,
    SAMPLE_RATE,
    SUBTYPE,
    DuplicateAcrossSets,
    Prompt,
    SetStore,
    analyze,
    level_warnings,
    load_prompts,
    room_tone_warnings,
)


class RecordError(Exception):
    pass


def _sd():
    try:
        import sounddevice as sd
    except OSError as e:  # PortAudio missing
        raise RecordError(f"Audio system not available: {e}") from None
    return sd


def list_devices() -> str:
    sd = _sd()
    apis = sd.query_hostapis()
    lines = ["Input devices (use the number with --device):"]
    default_in = sd.default.device[0]
    for i, d in enumerate(sd.query_devices()):
        if d["max_input_channels"] < 1:
            continue
        mark = "*" if i == default_in else " "
        api = apis[d["hostapi"]]["name"]
        lines.append(f" {mark}{i:>3}  {d['name']}  [{api}, default {int(d['default_samplerate'])} Hz]")
    twin = pick_wasapi_twin(list(sd.query_devices()), list(apis), default_in)
    lines.append("  * = Windows default.")
    if twin is not None:
        lines.append(f"  cvt record uses {twin} (WASAPI entry of the default mic) unless you pass --device.")
    return "\n".join(lines)


def pick_wasapi_twin(devices: list[dict], apis: list[dict], default_index: int) -> int | None:
    """The WASAPI entry of the Windows default mic (MME names are cut at 31 characters)."""
    if default_index is None or default_index < 0:
        return None
    base = devices[default_index]["name"].strip()
    for i, d in enumerate(devices):
        if (d["max_input_channels"] > 0 and apis[d["hostapi"]]["name"] == "Windows WASAPI"
                and d["name"].startswith(base)):
            return i
    return None


def resolve_device(sd, device: int | None) -> int | None:
    if device is not None:
        return device
    twin = pick_wasapi_twin(list(sd.query_devices()), list(sd.query_hostapis()), sd.default.device[0])
    return twin if twin is not None else device


def _check_device(sd, device: int | None) -> dict:
    info = sd.query_devices(device, "input")
    try:
        sd.check_input_settings(device=device, samplerate=SAMPLE_RATE, channels=1, dtype="float32")
    except Exception as e:  # noqa: BLE001 - PortAudio raises several types
        raise RecordError(
            f"The microphone '{info['name']}' does not accept {SAMPLE_RATE} Hz mono ({e}).\n"
            "Fix: Settings > System > Sound > your mic > Properties > Format: 48000 Hz, "
            "or pick another device with --list-devices / --device."
        ) from None
    api = sd.query_hostapis(info["hostapi"])["name"]
    return {"name": info["name"], "hostapi": api, "samplerate": SAMPLE_RATE}


def _record_until_enter(sd, device: int | None) -> np.ndarray:
    chunks: queue.Queue[np.ndarray] = queue.Queue()

    def callback(indata, frames, time, status):
        chunks.put(indata.copy())

    with sd.InputStream(device=device, samplerate=SAMPLE_RATE, channels=1, dtype="float32",
                        callback=callback):
        input("  ● recording... press Enter to stop ")
    parts = []
    while not chunks.empty():
        parts.append(chunks.get())
    return np.concatenate(parts).reshape(-1) if parts else np.zeros(0, dtype=np.float32)


def _record_seconds(sd, device: int | None, seconds: float) -> np.ndarray:
    audio = sd.rec(int(seconds * SAMPLE_RATE), samplerate=SAMPLE_RATE, channels=1,
                   dtype="float32", device=device)
    sd.wait()
    return audio.reshape(-1)


def _save_wav(path, audio: np.ndarray) -> None:
    import soundfile as sf

    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.wav")
    sf.write(tmp, audio, SAMPLE_RATE, subtype=SUBTYPE)
    tmp.replace(path)


def _show(prompt: Prompt, n: int, total: int) -> None:
    target = f"  (about {prompt.target_seconds:g} s)" if prompt.target_seconds else ""
    print(f"\n[{n}/{total}] {prompt.id}{target}")
    print(f"  {prompt.text}\n")


def record_set(recordings_dir, set_name: str, device: int | None, redo: list[str] | None,
               only_missing: bool = True, room_tone: bool = False) -> None:
    sd = _sd()
    store = SetStore(recordings_dir, set_name)
    prompts = load_prompts(set_name)
    device = resolve_device(sd, device)
    dev = _check_device(sd, device)
    if store.manifest["device"] and store.manifest["device"]["name"] != dev["name"]:
        print(f"WARNING: this set was started with '{store.manifest['device']['name']}', "
              f"now using '{dev['name']}'. Keep one mic for every set.")
    store.manifest["device"] = dev
    store.save()
    print(f"Set {set_name}: {len(prompts)} prompts, mic: {dev['name']} [{dev['hostapi']}]")
    if set_name == "D":
        print()
        print("Grupo D: NO leas la pregunta en voz alta. Léela en silencio y CONTÉSTALA hablando")
        print("libremente, como si hablaras con un amigo, durante más o menos 1 minuto.")

    if store.manifest["room_tone"] is None or room_tone:
        input(f"\nRoom tone: stay completely silent for {ROOM_TONE_SECONDS} s. Press Enter to start.")
        tone = _record_seconds(sd, device, ROOM_TONE_SECONDS)
        stats = analyze(tone)
        _save_wav(store.dir / "_room_tone.wav", tone)
        store.manifest["room_tone"] = {"noise_dbfs": stats["rms_dbfs"]}
        store.save()
        print(f"  room noise: {stats['rms_dbfs']} dBFS")
        for w in room_tone_warnings(stats):
            print(f"  WARNING: {w}")

    todo = [p for p in prompts if (redo and p.id in redo)
            or (not redo and (not only_missing or p.id not in store.done_ids()))]
    if not todo:
        print("Every prompt in this set is already recorded. Use --redo <id> to replace one.")
        return
    for n, prompt in enumerate(todo, 1):
        while True:
            _show(prompt, n, len(todo))
            cmd = input("  Enter = start   s = skip   q = quit > ").strip().lower()
            if cmd == "q":
                print("Stopped. Kept takes are saved; run the same command to continue.")
                return
            if cmd == "s":
                break
            audio = _record_until_enter(sd, device)
            stats = analyze(audio)
            print(f"  {stats['seconds']} s, peak {stats['peak_dbfs']} dBFS")
            for w in level_warnings(stats, prompt.target_seconds):
                print(f"  WARNING: {w}")
            choice = ""
            while choice not in ("k", "r"):
                choice = input("  k = keep   r = redo   p = play > ").strip().lower()
                if choice == "p":
                    sd.play(audio, SAMPLE_RATE)
                    sd.wait()
            if choice == "r":
                continue
            wav = store.wav_path(prompt.id)
            _save_wav(wav, audio)
            try:
                store.add_take(prompt, wav, stats)
            except DuplicateAcrossSets as e:
                wav.unlink(missing_ok=True)
                print(f"  ERROR: {e}")
                continue
            print("  saved.")
            break
    missing = [p.id for p in prompts if p.id not in store.done_ids()]
    print(f"\nSet {set_name}: {len(prompts) - len(missing)}/{len(prompts)} recorded."
          + (f" Missing: {', '.join(missing)}" if missing else " Complete."))


def status(recordings_dir) -> str:
    from cvt.recording import SETS, check_no_overlap

    lines = ["Recording status:"]
    for s in SETS:
        try:
            total = len(load_prompts(s))
        except FileNotFoundError:
            lines.append(f"  {s}: no prompts yet")
            continue
        store = SetStore(recordings_dir, s)
        secs = sum(t["seconds"] for t in store.manifest["takes"].values())
        noise = store.manifest["room_tone"]
        lines.append(f"  {s}: {len(store.done_ids())}/{total} takes, {secs / 60:.1f} min"
                     + (f", room noise {noise['noise_dbfs']} dBFS" if noise else ""))
    problems = check_no_overlap(recordings_dir)
    lines += [f"  ERROR: {p}" for p in problems] or ["  No audio is shared between sets."]
    return "\n".join(lines)


if __name__ == "__main__":  # pragma: no cover
    sys.exit("Use: cvt record")
