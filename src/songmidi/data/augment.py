"""Real-world piano conditions, as plain numpy/scipy DSP (D26): room echo from generated
impulse responses, EQ tilt, background noise, gain and an MP3 round trip.
All functions keep the length and timing of the input, so labels stay valid."""

from __future__ import annotations

import io

import numpy as np
import soundfile as sf
from scipy import signal

from songmidi.types import SAMPLE_RATE


def room_ir(rng: np.random.Generator, rt60: float, sr: int = SAMPLE_RATE) -> np.ndarray:
    """Synthetic room response: direct sound + a few early reflections + decaying noise tail
    (energy falls 60 dB after rt60 seconds)."""
    n = int(rt60 * sr)
    t = np.arange(n) / sr
    ir = rng.standard_normal(n) * np.exp(-6.9 * t / rt60)  # ln(1000) = 6.9 -> -60 dB
    ir *= np.clip(t / 0.01, 0, 1)  # tail builds up over the first 10 ms
    for _ in range(6):  # early reflections 3-40 ms
        ir[int(rng.uniform(0.003, 0.04) * sr)] += rng.uniform(0.2, 0.6)
    ir[0] = 1.0  # direct sound first, so onsets do not move
    return ir / np.sqrt(np.sum(ir**2))


def reverb(x: np.ndarray, ir: np.ndarray, wet: float) -> np.ndarray:
    tail = signal.fftconvolve(x, ir)[: len(x)]
    return (1 - wet) * x + wet * tail * (np.std(x) / (np.std(tail) + 1e-9))


def eq_tilt(x: np.ndarray, db: float, sr: int = SAMPLE_RATE) -> np.ndarray:
    """Positive db = brighter, negative = darker: a first-order shelf around 1 kHz."""
    b, a = signal.butter(1, 1000, btype="high", fs=sr)
    highs = signal.lfilter(b, a, x)
    return x + (10 ** (db / 20) - 1) * highs


def add_noise(x: np.ndarray, rng: np.random.Generator, snr_db: float) -> np.ndarray:
    noise = rng.standard_normal(len(x))
    noise = signal.lfilter([1.0], [1.0, -0.95], noise)  # brownish: room/hiss mix
    p_sig = np.mean(x**2) + 1e-12
    noise *= np.sqrt(p_sig / (10 ** (snr_db / 10)) / (np.mean(noise**2) + 1e-12))
    return x + noise


def mp3_roundtrip(x: np.ndarray, sr: int = SAMPLE_RATE, quality: float = 0.6) -> np.ndarray:
    """Encode and decode as MP3 (libsndfile), then undo the codec delay by cross-correlation
    so note timing is unchanged. quality: 0 = best, 1 = worst."""
    buf = io.BytesIO()
    sf.write(buf, np.clip(x, -1, 1), sr, format="MP3", compression_level=quality)
    buf.seek(0)
    y, _ = sf.read(buf, dtype="float32")
    max_lag = min(4000, len(y) - 1)
    seg = slice(0, min(len(x), sr * 5))
    corr = signal.correlate(y[: seg.stop + max_lag], x[seg], mode="valid")[: max_lag + 1]
    lag = int(np.argmax(corr))
    y = y[lag: lag + len(x)]
    return np.pad(y, (0, len(x) - len(y))).astype(np.float32)


def random_augment(x: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """One random real-world condition chain (each effect applied with some probability)."""
    y = x.astype(np.float64)
    if rng.random() < 0.7:
        y = reverb(y, room_ir(rng, rng.uniform(0.2, 1.5)), rng.uniform(0.15, 0.6))
    if rng.random() < 0.6:
        y = eq_tilt(y, rng.uniform(-8, 6))
    if rng.random() < 0.5:
        y = add_noise(y, rng, rng.uniform(15, 40))
    y *= 10 ** (rng.uniform(-12, 0) / 20) / (np.abs(y).max() + 1e-9)  # peak -12..0 dBFS
    if rng.random() < 0.4:
        y = mp3_roundtrip(y, quality=rng.uniform(0.3, 0.9))
    return y.astype(np.float32)
