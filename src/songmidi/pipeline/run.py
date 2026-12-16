"""Song -> two-hand, beat-mapped MIDI. Each stage frees the GPU before the next one starts."""

from __future__ import annotations

import gc
import re
import subprocess
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np
import torch

from songmidi.audio.io import load_mix, to_mono_resampled
from songmidi.models.registry import MODELS as MODELS  # re-exported for server/
from songmidi.models.registry import get_model
from songmidi.pipeline.beats import track_beats
from songmidi.pipeline.export import write_midi
from songmidi.pipeline.hands_model import get_hand_splitter
from songmidi.pipeline.postprocess import decode_notes, filter_ghost_notes
from songmidi.pipeline.separate import get_separator
from songmidi.types import SAMPLE_RATE

LIBRARY = Path("data/library")
# Phase 6 tuning: no setting helps either model; this one costs <0.001 F1
GHOST = {"min_duration": 0.05, "min_velocity": 20}


def song_id(path: Path) -> str:
    return re.sub(r"[^a-z0-9]+", "-", path.stem.lower()).strip("-") or "song"


def _git_sha() -> str:
    try:
        out = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True,
                             text=True, check=True)
        return out.stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "uncommitted"


def _free_gpu() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def transcribe_song(song: Path, model: str = "hft_finetuned",
                    separator: str | None = "bs_roformer", library: Path = LIBRARY,
                    echo: Callable[[str], None] = print,
                    stage: Callable[[str], None] = lambda name: None,
                    hands: str = "model") -> Path:
    """`stage` is told each step as it starts (separating, transcribing, beats, hands, export)."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    out_dir = library / song_id(song)
    times: dict[str, float] = {}

    t = time.perf_counter()
    mix, sr = load_mix(song)
    duration = len(mix) / sr
    times["load"] = time.perf_counter() - t

    t = time.perf_counter()
    stage("separating")
    if separator:
        stem_path = out_dir / f"piano_{separator}.wav"
        if stem_path.exists():
            echo(f"separate: cached {stem_path}")
        else:
            sep = get_separator(separator, device)
            sep.separate(mix, sr, stem_path)
            del sep
            _free_gpu()
        stem, stem_sr = load_mix(stem_path)
    else:
        stem, stem_sr = mix, sr
    times["separate"] = time.perf_counter() - t

    t = time.perf_counter()
    stage("transcribing")
    net = get_model(model)
    pred = net.transcribe(to_mono_resampled(stem, stem_sr), SAMPLE_RATE)
    del net
    _free_gpu()
    raw = decode_notes(pred)
    notes = filter_ghost_notes(raw, **GHOST)
    times["transcribe"] = time.perf_counter() - t

    t = time.perf_counter()
    stage("beats")
    beats, downbeats = track_beats(mix, sr, device)
    _free_gpu()
    times["beats"] = time.perf_counter() - t

    t = time.perf_counter()
    stage("hands")
    hands_used, split = get_hand_splitter(hands, echo=echo)
    right = split(notes)
    stage("export")
    label = (f"songmidi model={model} hands={hands_used} separator={separator or 'none'} "
             f"version={_git_sha()}")
    midi_path = write_midi(out_dir / f"{model}.mid", notes, right, beats, downbeats, label)
    times["hands+export"] = time.perf_counter() - t

    total = sum(times.values())
    bpm = 60 / np.median(np.diff(beats)) if len(beats) > 1 else float("nan")
    echo(f"song: {song.name} ({duration / 60:.1f} min) -> {midi_path}")
    echo(f"notes: {len(notes)} ({len(raw) - len(notes)} ghost notes removed), "
         f"right {int(right.sum())} / left {int((~right).sum())}")
    echo(f"beats: {len(beats)} (~{bpm:.0f} bpm), downbeats: {len(downbeats)}")
    echo("timings: " + ", ".join(f"{k} {v:.1f} s" for k, v in times.items())
         + f" | total {total:.1f} s")
    if device == "cuda":
        echo(f"peak VRAM (torch): {torch.cuda.max_memory_allocated() / 1024**3:.2f} GB")
    return midi_path
