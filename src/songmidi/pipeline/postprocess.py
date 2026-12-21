"""Frame predictions -> notes.

First version: a faithful port of hFT-Transformer's `mpe2note` (MIT): onset peaks with
sub-frame interpolation; each note ends at the shorter of the next offset peak and the
point where the frame probability drops, never past the next onset of the same key.
It only walks frames above threshold, so it is fast enough for full pieces.
"""

from __future__ import annotations

import numpy as np

from songmidi.inference.base import FramePredictions
from songmidi.types import MIN_PITCH, N_KEYS


def _peaks(x: np.ndarray, thr: float, hop: float) -> list[tuple[int, float]]:
    """Local maxima >= thr (plateaus allowed) with parabolic-style time refinement."""
    out, n = [], len(x)
    for i in np.flatnonzero(x >= thr):
        v = x[i]
        ii = i - 1
        while ii >= 0 and x[ii] == v:
            ii -= 1
        if ii >= 0 and x[ii] > v:
            continue
        ii = i + 1
        while ii < n and x[ii] == v:
            ii += 1
        if ii < n and x[ii] > v:
            continue
        if i == 0 or i == n - 1 or x[i - 1] == x[i + 1]:
            t = i * hop
        elif x[i - 1] > x[i + 1]:
            t = i * hop - hop * 0.5 * (x[i - 1] - x[i + 1]) / (v - x[i + 1])
        else:
            t = i * hop + hop * 0.5 * (x[i + 1] - x[i - 1]) / (v - x[i - 1])
        out.append((int(i), float(t)))
    return out


def decode_notes(pred: FramePredictions, thr_onset: float = 0.5, thr_offset: float = 0.5,
                 thr_frame: float = 0.5) -> np.ndarray:
    """Returns [N, 4] (onset, offset, pitch, velocity), sorted by onset then pitch."""
    if pred.notes is not None:
        return pred.notes
    hop = 1.0 / pred.fps
    n_frames = len(pred.onset)
    notes: list[list[float]] = []
    for j in range(N_KEYS):
        ons = _peaks(pred.onset[:, j], thr_onset, hop)
        offs = _peaks(pred.offset[:, j], thr_offset, hop)
        off_locs = np.array([loc for loc, _ in offs], dtype=np.int64)
        frame = pred.frame[:, j]
        for k, (loc_on, t_on) in enumerate(ons):
            if k + 1 < len(ons):
                loc_next, t_next = ons[k + 1]
            else:
                loc_next, t_next = n_frames, (n_frames - 1) * hop
            idx = int(np.searchsorted(off_locs, loc_on, side="right"))
            has_off = idx < len(offs)
            loc_off, t_off = offs[idx] if has_off else (loc_on + 1, t_next)
            if loc_off > loc_next:
                loc_off, t_off = loc_next, t_next
            below = np.flatnonzero(frame[loc_on + 1:loc_next] < thr_frame)
            has_frame_end = len(below) > 0
            loc_end = loc_on + 1 + int(below[0]) if has_frame_end else loc_on + 1
            t_end = loc_end * hop
            if has_off and has_frame_end:
                t_stop = t_off if loc_off <= loc_end else t_end
            elif has_off:
                t_stop = t_off
            elif has_frame_end:
                t_stop = t_end
            else:
                t_stop = t_next
            vel = int(pred.velocity[loc_on, j])
            if vel <= 0:
                continue
            pitch = j + MIN_PITCH
            if notes and notes[-1][2] == pitch and t_on < notes[-1][1]:
                notes[-1][1] = t_on
            notes.append([t_on, t_stop, pitch, vel])
    arr = np.array(notes, dtype=np.float64).reshape(-1, 4)
    return arr[np.lexsort((arr[:, 2], arr[:, 0]))]


def filter_ghost_notes(notes: np.ndarray, min_duration: float = 0.0,
                       min_velocity: float = 0.0) -> np.ndarray:
    """Drop notes that are both very short and very quiet (typical separator/reverb ghosts).
    Onset confidence is handled by decode_notes' thr_onset."""
    ghost = (notes[:, 1] - notes[:, 0] < min_duration) & (notes[:, 3] < min_velocity)
    return notes[~ghost]
