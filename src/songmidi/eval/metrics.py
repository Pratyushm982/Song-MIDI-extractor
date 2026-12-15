"""mir_eval note and frame metrics on [N, 4] note lists (onset, offset, pitch, velocity)."""

from __future__ import annotations

import mir_eval
import numpy as np

from songmidi.data.labels import notes_to_rolls
from songmidi.types import FPS


def _clean(notes: np.ndarray) -> np.ndarray:
    return notes[notes[:, 1] > notes[:, 0]]  # mir_eval needs positive durations


def score(ref: np.ndarray, est: np.ndarray) -> dict[str, float]:
    """Standard MAESTRO metrics (50 ms onset tolerance; offsets within 20% or 50 ms)."""
    ref, est = _clean(ref), _clean(est)
    ri, rp, rv = ref[:, :2], mir_eval.util.midi_to_hz(ref[:, 2]), ref[:, 3]
    ei, ep, ev = est[:, :2], mir_eval.util.midi_to_hz(est[:, 2]), est[:, 3]
    out: dict[str, float] = {}
    p, r, f, _ = mir_eval.transcription.precision_recall_f1_overlap(ri, rp, ei, ep,
                                                                    offset_ratio=None)
    out.update(note_p=p, note_r=r, note_f1=f)
    _, _, f, _ = mir_eval.transcription.precision_recall_f1_overlap(ri, rp, ei, ep)
    out["note_offset_f1"] = f
    _, _, f, _ = mir_eval.transcription_velocity.precision_recall_f1_overlap(
        ri, rp, rv, ei, ep, ev)
    out["note_offset_velocity_f1"] = f
    # frame F1 on 62.5 fps rolls built from both note lists
    n = int(np.ceil(max(ref[:, 1].max(initial=0), est[:, 1].max(initial=0)) * FPS)) + 1
    rf = notes_to_rolls(ref, n)["frame"] > 0
    ef = notes_to_rolls(est, n)["frame"] > 0
    tp = float((rf & ef).sum())
    out["frame_f1"] = 2 * tp / max(rf.sum() + ef.sum(), 1)
    return {k: float(v) for k, v in out.items()}
