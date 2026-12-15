import numpy as np
import pytest

from songmidi.eval.metrics import score
from songmidi.inference.base import FramePredictions
from songmidi.pipeline.postprocess import decode_notes
from songmidi.types import MIN_PITCH

REF = np.array([[0.5, 1.0, 60, 80], [1.0, 1.5, 64, 90], [2.0, 3.0, 67, 70], [2.0, 2.5, 48, 60]])


def test_reference_vs_itself_is_perfect():
    s = score(REF, REF.copy())
    assert all(v == pytest.approx(1.0) for v in s.values())


def test_shifted_copy():
    small = REF.copy()
    small[:, :2] += 0.03  # within 50 ms onset tolerance; offsets within 50 ms too
    s = score(REF, small)
    assert s["note_f1"] == pytest.approx(1.0) and s["note_offset_f1"] == pytest.approx(1.0)
    big = REF.copy()
    big[:, :2] += 0.1  # every onset off by 100 ms -> no note matches
    assert score(REF, big)["note_f1"] == 0.0


def test_missing_and_extra_notes():
    est = np.vstack([REF[:2], [[4.0, 4.5, 72, 80]]])  # 2 of 4 found, 1 false positive
    s = score(REF, est)
    assert s["note_p"] == pytest.approx(2 / 3) and s["note_r"] == pytest.approx(0.5)


def test_decode_notes_from_frames():
    t = 100
    z = np.zeros((t, 88), np.float32)
    onset, frame, offset, vel = z.copy(), z.copy(), z.copy(), z.copy()
    k = 60 - MIN_PITCH
    onset[10, k], frame[10:40, k], offset[40, k], vel[10, k] = 0.9, 0.9, 0.9, 77
    notes = decode_notes(FramePredictions(onset, frame, offset, vel, fps=62.5))
    assert notes.shape == (1, 4)
    on, off, pitch, v = notes[0]
    assert (on, pitch, v) == (pytest.approx(10 / 62.5), 60, 77)
    assert off == pytest.approx(40 / 62.5)
