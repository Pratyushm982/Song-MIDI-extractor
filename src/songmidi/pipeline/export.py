"""Write notes as MIDI per the contract (plan 6.3): format 1, tracks "Right Hand" (ch 0) and
"Left Hand" (ch 1), a tempo map with one tempo event per beat, a time signature from the
downbeats and a `songmidi model=... version=...` text event. Notes keep their real times;
the tempo map only places bar lines (D12)."""

from __future__ import annotations

from pathlib import Path

import mido
import numpy as np

TPB = 480  # ticks per beat


def beats_per_bar(beats: np.ndarray, downbeats: np.ndarray) -> int:
    """Most common number of beats between consecutive downbeats (4 if unknown)."""
    if len(downbeats) < 2:
        return 4
    idx = np.searchsorted(beats, downbeats - 1e-3)
    counts = np.diff(idx)
    counts = counts[(counts >= 2) & (counts <= 12)]
    return int(np.bincount(counts).argmax()) if len(counts) else 4


def tempo_map(beats: np.ndarray, downbeats: np.ndarray) -> tuple[np.ndarray, np.ndarray, int]:
    """Anchor (seconds, ticks) pairs and beats per bar. The first downbeat lands on a bar line;
    the stretch before the first beat is filled with whole pickup beats."""
    beats = np.asarray(beats, dtype=np.float64)
    if len(beats) < 2:  # no usable beats: plain 120 bpm, 4/4
        return np.array([0.0, 0.5]), np.array([0, TPB]), 4
    bpb = beats_per_bar(beats, np.asarray(downbeats, dtype=np.float64))
    first_down = int(np.searchsorted(beats, downbeats[0] - 1e-3)) if len(downbeats) else 0
    pre = (-first_down) % bpb  # beats needed before beats[0] so the first downbeat is a bar line
    if pre and beats[0] < 0.05:  # no room for pickup beats: start the map at the first downbeat
        beats, pre = beats[first_down:], 0
    if pre == 0 and beats[0] > 1e-3:
        pre = bpb
    secs = np.concatenate([[0.0], beats]) if pre else beats
    ticks = np.concatenate([[0], (pre + np.arange(len(beats))) * TPB]) if pre else \
        np.arange(len(beats)) * TPB
    return secs, ticks, bpb


def _to_ticks(t: np.ndarray, secs: np.ndarray, ticks: np.ndarray) -> np.ndarray:
    """Seconds -> ticks along the piecewise-linear map, extrapolating with the end tempos."""
    lo = (ticks[1] - ticks[0]) / (secs[1] - secs[0])
    hi = (ticks[-1] - ticks[-2]) / (secs[-1] - secs[-2])
    out = np.interp(t, secs, ticks)
    out = np.where(t < secs[0], ticks[0] + (t - secs[0]) * lo, out)
    out = np.where(t > secs[-1], ticks[-1] + (t - secs[-1]) * hi, out)
    return np.round(out).astype(np.int64)


def write_midi(path: Path, notes: np.ndarray, right: np.ndarray, beats: np.ndarray,
               downbeats: np.ndarray, label: str) -> Path:
    """notes: [N, 4] (onset, offset, pitch, velocity); right: bool [N] (True = right hand)."""
    secs, ticks, bpb = tempo_map(np.asarray(beats), np.asarray(downbeats))
    meta: list[tuple[int, int, mido.MetaMessage]] = [
        (0, 0, mido.MetaMessage("time_signature", numerator=bpb, denominator=4)),
        (0, 0, mido.MetaMessage("text", text=label)),
    ]
    for k in range(len(secs) - 1):
        us = round((secs[k + 1] - secs[k]) / ((ticks[k + 1] - ticks[k]) / TPB) * 1e6)
        meta.append((int(ticks[k]), 0, mido.MetaMessage("set_tempo", tempo=max(us, 1))))

    on = _to_ticks(notes[:, 0], secs, ticks)
    off = np.maximum(_to_ticks(notes[:, 1], secs, ticks), on + 1)
    mid = mido.MidiFile(type=1, ticks_per_beat=TPB)
    for name, ch, mask in (("Right Hand", 0, right), ("Left Hand", 1, ~right)):
        # (tick, order, msg): at the same tick, meta first, then note-offs, then note-ons
        events = [(t, 0, m) for t, _, m in meta] if ch == 0 else []
        for i in np.flatnonzero(mask):
            p, v = int(notes[i, 2]), int(np.clip(notes[i, 3], 1, 127))
            events.append((int(on[i]), 2, mido.Message("note_on", channel=ch, note=p, velocity=v)))
            events.append((int(off[i]), 1, mido.Message("note_off", channel=ch, note=p)))
        events.sort(key=lambda e: (e[0], e[1]))
        track = mido.MidiTrack([mido.MetaMessage("track_name", name=name)])
        now = 0
        for t, _, m in events:
            track.append(m.copy(time=t - now))
            now = t
        mid.tracks.append(track)
    path.parent.mkdir(parents=True, exist_ok=True)
    mid.save(path)
    return path
