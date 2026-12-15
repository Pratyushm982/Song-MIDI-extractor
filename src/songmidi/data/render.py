"""MIDI -> audio with FluidSynth and other pianos; builds the robust-piano dataset (Phase 5)."""

from __future__ import annotations

import csv
import os
import random
import subprocess
import sys
import tempfile
import zlib
from collections.abc import Callable
from pathlib import Path

import numpy as np
import soundfile as sf

from songmidi.audio.io import save_flac, to_mono_resampled
from songmidi.data.augment import random_augment
from songmidi.data.dataset import pick_subset, read_manifest
from songmidi.types import SAMPLE_RATE

BELOW_NORMAL = 0x00004000  # Windows process priority (light mode, D24)


def render_midi(fluidsynth: Path, sf2: Path, midi: Path, sr: int = SAMPLE_RATE) -> np.ndarray:
    """Render a MIDI file with one SoundFont: mono float32 at sr, 1 CPU core, no built-in
    reverb/chorus (our own augmentation adds the room)."""
    fd, wav = tempfile.mkstemp(suffix=".wav")
    os.close(fd)
    try:
        cmd = [str(fluidsynth), "-ni", "-q", "-R", "0", "-C", "0", "-g", "0.6",
               "-r", str(sr), "-o", "synth.cpu-cores=1", "-o", "synth.polyphony=256",
               "-F", wav, "-T", "wav", str(sf2), str(midi)]
        flags = BELOW_NORMAL if sys.platform == "win32" else 0
        subprocess.run(cmd, check=True, capture_output=True, creationflags=flags)
        audio, file_sr = sf.read(wav, dtype="float32", always_2d=False)
    finally:
        os.remove(wav)
    return to_mono_resampled(audio, file_sr, sr)


def _pick_hours(rows: list[dict], hours: float, seed: str) -> list[dict]:
    rows = sorted(rows, key=lambda r: r["id"])
    random.Random(seed).shuffle(rows)
    out, total = [], 0.0
    for r in rows:
        if total >= hours * 3600:
            break
        out.append(r)
        total += float(r["duration"])
    return out


def plan_pieces(cfg: dict) -> list[dict]:
    """(split, piece, font, augmented) jobs. Train/validation use only train fonts, test only
    held-out fonts; MAESTRO's own splits keep pieces from overlapping."""
    man, seed = cfg["maestro_manifest"], cfg.get("seed", 0)
    s = cfg["splits"]
    jobs = []
    for split, rows in (("train", _pick_hours(read_manifest(man, "train"), s["train"],
                                              f"{seed}-train")),
                        ("validation", _pick_hours(read_manifest(man, "validation"),
                                                   s["validation"], f"{seed}-val")),
                        ("test", pick_subset(read_manifest(man, "test"), int(s["test"])))):
        fonts = cfg["test_fonts"] if split == "test" else cfg["train_fonts"]
        for k, r in enumerate(rows):
            jobs.append({"split": split, "piece": r, "font": fonts[k % len(fonts)],
                         "augmented": split != "train"})
    return jobs


def build_robust(cfg: dict, echo: Callable[[str], None] = print) -> Path:
    out = Path(cfg["out_dir"])
    fs, sf_dir = Path(cfg["fluidsynth"]), Path(cfg["soundfonts_dir"])
    if not fs.exists():
        raise FileNotFoundError(f"{fs} missing: run scripts/fetch_soundfonts.py")
    jobs = plan_pieces(cfg)

    def audio_path(j: dict) -> Path:
        return out / "audio" / j["split"] / f"{j['piece']['id']}__{j['font']}.flac"

    todo = [j for j in jobs if not audio_path(j).exists()]
    echo(f"{len(jobs)} renders planned, {len(jobs) - len(todo)} done, {len(todo)} to render")
    for k, j in enumerate(todo, 1):
        p = j["piece"]
        audio = render_midi(fs, sf_dir / f"{j['font']}.sf2", Path(p["midi"]))
        audio = audio[: int((float(p["duration"]) + 1.0) * SAMPLE_RATE)]  # cut long tails
        if np.abs(audio).max() < 1e-4:
            raise RuntimeError(f"silent render: {j['font']} has no piano preset 0?")
        audio *= 0.89 / np.abs(audio).max()  # peak -1 dBFS
        if j["augmented"]:  # fixed per piece: same conditions on every rebuild
            rng = np.random.default_rng(zlib.crc32(f"{p['id']}|{j['font']}".encode()))
            audio = random_augment(audio, rng)
        save_flac(audio_path(j), audio)
        echo(f"[{k}/{len(todo)}] {j['split']:10s} {j['font']:12s} "
             f"{float(p['duration']) / 60:5.1f} min  {p['id'][:45]}")

    manifest = out / "manifest.csv"
    hours: dict[tuple[str, str], float] = {}
    disk = 0
    with manifest.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["split", "id", "audio", "midi", "duration", "font", "augmented"])
        for j in jobs:
            p, a = j["piece"], audio_path(j)
            midi = os.path.relpath(p["midi"], out).replace("\\", "/")
            w.writerow([j["split"], f"{p['id']}__{j['font']}", a.relative_to(out).as_posix(),
                        midi, p["duration"], j["font"], int(j["augmented"])])
            key = (j["split"], j["font"])
            hours[key] = hours.get(key, 0.0) + float(p["duration"]) / 3600
            disk += a.stat().st_size
    for (split, font), h in sorted(hours.items()):
        echo(f"{split:10s} {font:13s} {h:5.2f} h")
    echo(f"disk: {disk / 1024**3:.2f} GB in {out}; manifest: {manifest}")
    return manifest
