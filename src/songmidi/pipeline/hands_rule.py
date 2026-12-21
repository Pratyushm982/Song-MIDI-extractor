"""Rule-based left/right hand split (baseline until the learned model in Phase 11).

Notes are taken chord by chord (onsets within 30 ms). For each chord, the notes starting
within +-1 s form its context; if they span at least an octave, the boundary target is the
middle of the widest pitch gap among them (melody vs accompaniment). The boundary follows
that target with an exponential moving average (smoothing), clamped to C3..E5. Then a hand
spanning more than SPAN semitones hands its innermost notes to the other hand.
"""

from __future__ import annotations

import numpy as np

SPAN = 14  # widest comfortable reach in semitones (a ninth)
CHORD_GAP = 0.03
CONTEXT = 1.0  # seconds either side
ALPHA = 0.3  # EMA step for the boundary


def split_hands(notes: np.ndarray) -> np.ndarray:
    """notes: [N, 4]. Returns bool [N], True = right hand."""
    right = np.zeros(len(notes), dtype=bool)
    if not len(notes):
        return right
    order = np.argsort(notes[:, 0], kind="stable")
    onsets, pitches_all = notes[order, 0], notes[order, 2]
    starts = np.flatnonzero(np.diff(onsets, prepend=-1.0) > CHORD_GAP)
    boundary = 60.0
    for a, b in zip(starts, [*starts[1:], len(order)], strict=True):
        lo, hi = np.searchsorted(onsets, [onsets[a] - CONTEXT, onsets[a] + CONTEXT])
        ctx = np.unique(pitches_all[lo:hi])
        if ctx[-1] - ctx[0] >= 12:
            g = int(np.argmax(np.diff(ctx)))
            boundary += ALPHA * ((ctx[g] + ctx[g + 1]) / 2 - boundary)
        boundary = float(np.clip(boundary, 48, 76))
        idx = order[a:b][np.argsort(pitches_all[a:b], kind="stable")]  # chord, low to high
        p = notes[idx, 2]
        is_r = p >= boundary
        while is_r.sum() > 1 and p[is_r].max() - p[is_r].min() > SPAN:
            is_r[np.flatnonzero(is_r)[0]] = False
        while (~is_r).sum() > 1 and p[~is_r].max() - p[~is_r].min() > SPAN:
            is_r[np.flatnonzero(~is_r)[-1]] = True
        right[idx] = is_r
    return right
