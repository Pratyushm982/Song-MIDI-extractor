"""MIDI -> note list -> onset/frame/offset/velocity rolls over 88 keys."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pretty_midi

from songmidi.types import FPS, MIN_PITCH, N_KEYS


def _pedal_intervals(cc: list[pretty_midi.ControlChange], end: float) -> list[tuple[float, float]]:
    """Sustain (CC64 >= 64) down/up time pairs."""
    intervals, down = [], None
    for c in sorted(cc, key=lambda c: c.time):
        if c.number != 64:
            continue
        if c.value >= 64 and down is None:
            down = c.time
        elif c.value < 64 and down is not None:
            intervals.append((down, c.time))
            down = None
    if down is not None:
        intervals.append((down, end))
    return intervals


def midi_to_notes(path: str | Path, sustain: bool = True) -> np.ndarray:
    """Read a MIDI file into a [N, 4] note list (onset, offset, pitch, velocity).

    With sustain, a note released while the pedal is down lasts until the pedal
    goes up, cut short by the next onset of the same pitch (as in Onsets and Frames).
    """
    pm = pretty_midi.PrettyMIDI(str(path))
    end = pm.get_end_time()
    rows = []
    for inst in pm.instruments:
        if inst.is_drum:
            continue
        pedals = _pedal_intervals(inst.control_changes, end) if sustain else []
        for n in inst.notes:
            off = n.end
            for down, up in pedals:
                if down <= n.end < up:
                    off = up
                    break
            rows.append((n.start, off, n.pitch, n.velocity))
    notes = np.array(sorted(rows), dtype=np.float64).reshape(-1, 4)
    # clip each extended note at the next onset of the same pitch
    for pitch in np.unique(notes[:, 2]):
        idx = np.flatnonzero(notes[:, 2] == pitch)
        nxt = notes[idx[1:], 0]
        notes[idx[:-1], 1] = np.minimum(notes[idx[:-1], 1], nxt)
    return notes


def notes_to_rolls(notes: np.ndarray, n_frames: int, start: float = 0.0,
                   fps: float = FPS) -> dict[str, np.ndarray]:
    """Rolls of shape [n_frames, 88] for the window starting at `start` seconds.

    onset/offset: 1 at the note's start/end frame (only if that frame is in the window).
    frame: 1 from onset to offset (at least one frame). velocity: velocity/127 at onsets.
    """
    rolls = {k: np.zeros((n_frames, N_KEYS), dtype=np.float32)
             for k in ("onset", "frame", "offset", "velocity")}
    for onset, offset, pitch, vel in notes:
        key = int(pitch) - MIN_PITCH
        if not 0 <= key < N_KEYS:
            continue
        on_f = int(round((onset - start) * fps))
        off_f = max(int(round((offset - start) * fps)), on_f + 1)
        if off_f <= 0 or on_f >= n_frames:
            continue
        rolls["frame"][max(on_f, 0):min(off_f, n_frames), key] = 1.0
        if 0 <= on_f < n_frames:
            rolls["onset"][on_f, key] = 1.0
            rolls["velocity"][on_f, key] = vel / 127.0
        if 0 <= off_f < n_frames:
            rolls["offset"][off_f, key] = 1.0
    return rolls


def notes_to_soft_rolls(notes: np.ndarray, n_frames: int, start: float = 0.0,
                        fps: float = FPS) -> dict[str, np.ndarray]:
    """hFT's soft onset/offset triangles with velocity in [0, 1]: a one-frame-late onset still
    earns most of the label, so the model is not pushed to hedge (own_crnn_v2)."""
    rolls = notes_to_hft_labels(notes, n_frames, start, fps)
    rolls["velocity"] = rolls["velocity"].astype(np.float32) / 127.0
    return rolls


def notes_to_hft_labels(notes: np.ndarray, n_frames: int, start: float = 0.0,
                        fps: float = FPS, tolerance: int = 3) -> dict[str, np.ndarray]:
    """hFT-Transformer training targets (port of Sony's corpus/conv_note2label.py).

    onset/offset: soft triangles, 1.0 at the exact time, 0 at +-tolerance frames (50 ms).
    frame: 1 from the onset frame to the offset frame inclusive.
    velocity: int class 0-127 on frames where the onset value >= 0.5, else 0 (no onset).
    An offset is not labelled when a same-pitch note starts at that exact time.
    """
    onset = np.zeros((n_frames, N_KEYS), np.float32)
    offset = np.zeros((n_frames, N_KEYS), np.float32)
    frame = np.zeros((n_frames, N_KEYS), np.float32)
    velocity = np.zeros((n_frames, N_KEYS), np.int64)
    starts = {(float(n[0]), int(n[2])) for n in notes}
    lo, hi = start - (tolerance + 1) / fps, start + (n_frames + tolerance + 1) / fps

    def ramp(t: float, key: int, target: np.ndarray, vel: int | None) -> None:
        c = int(np.floor((t - start) * fps + 0.5))
        for f in [*range(c, c + tolerance + 1), *range(c - 1, c - tolerance - 1, -1)]:
            if not 0 <= f < n_frames:
                continue
            val = max(0.0, 1.0 - abs(start + f / fps - t) * fps / tolerance)
            target[f, key] = max(target[f, key], val)
            if vel is not None and target[f, key] >= 0.5 and (f >= c or velocity[f, key] == 0):
                velocity[f, key] = vel

    for on, off, pitch, vel in notes:
        key = int(pitch) - MIN_PITCH
        if not 0 <= key < N_KEYS or off < lo or on > hi:
            continue
        ramp(float(on), key, onset, int(vel))
        on_f = int(np.floor((on - start) * fps + 0.5))
        off_f = int(np.floor((off - start) * fps + 0.5))
        frame[max(on_f, 0):max(min(off_f + 1, n_frames), 0), key] = 1.0
        if (float(off), int(pitch)) not in starts:
            ramp(float(off), key, offset, None)
    return {"onset": onset, "offset": offset, "frame": frame, "velocity": velocity}
