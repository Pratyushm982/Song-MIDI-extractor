"""Read and write audio as mono float32 at the model sample rate."""

from __future__ import annotations

import io
import os
import shutil
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
import soxr

from songmidi.types import SAMPLE_RATE


def to_mono_resampled(audio: np.ndarray, sr: int, target_sr: int = SAMPLE_RATE) -> np.ndarray:
    """Mix down to mono and resample; returns float32 [samples]."""
    if audio.ndim == 2:
        audio = audio.mean(axis=1)
    audio = audio.astype(np.float32, copy=False)
    if sr != target_sr:
        audio = soxr.resample(audio, sr, target_sr, quality="HQ").astype(np.float32)
    return audio


def load_mix(path: Path) -> tuple[np.ndarray, int]:
    """Any song file -> ([samples, channels] float32, sr). libsndfile reads WAV/FLAC/MP3/OGG;
    anything else (m4a, ...) is decoded by ffmpeg."""
    try:
        return sf.read(path, dtype="float32", always_2d=True)
    except sf.LibsndfileError:
        if not shutil.which("ffmpeg"):
            raise RuntimeError(f"cannot read {path}: install ffmpeg for this format") from None
        cmd = ["ffmpeg", "-v", "error", "-i", str(path), "-f", "wav", "-acodec", "pcm_f32le", "-"]
        wav = subprocess.run(cmd, capture_output=True, check=True).stdout
        return sf.read(io.BytesIO(wav), dtype="float32", always_2d=True)


def load_audio(source: Any, target_sr: int = SAMPLE_RATE) -> np.ndarray:
    """Load a file path or file-like object as mono float32 at target_sr."""
    audio, sr = sf.read(source, dtype="float32", always_2d=False)
    return to_mono_resampled(audio, sr, target_sr)


def save_flac(path: Path, audio: np.ndarray, sr: int = SAMPLE_RATE) -> None:
    """Write 16-bit FLAC atomically, so an interrupted run never leaves a half file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.flac")
    sf.write(tmp, np.clip(audio, -1.0, 1.0), sr, subtype="PCM_16", format="FLAC")
    os.replace(tmp, path)
