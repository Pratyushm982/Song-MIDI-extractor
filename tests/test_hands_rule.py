import numpy as np

from songmidi.pipeline.hands_rule import SPAN, split_hands


def _notes(rows):
    return np.array([[t, t + 0.4, p, 80] for t, p in rows], dtype=float)


def test_bass_left_melody_right():
    rows = []
    for k in range(16):
        rows += [(k * 0.5, 40 + k % 3), (k * 0.5, 76 + k % 5)]
    notes = _notes(rows)
    right = split_hands(notes)
    assert not right[notes[:, 2] < 50].any()
    assert right[notes[:, 2] > 70].all()


def test_wide_chord_respects_hand_span():
    notes = _notes([(0.0, p) for p in (36, 43, 48, 52, 55, 59, 62)])  # 26 semitones wide
    right = split_hands(notes)
    for hand in (right, ~right):
        p = notes[hand, 2]
        assert p.max() - p.min() <= SPAN


def test_boundary_follows_a_high_piece():
    # accompaniment at 64-67 under a melody at 79-84: the accompaniment ends up left
    rows = []
    for k in range(40):
        rows += [(k * 0.5, 64 + k % 4), (k * 0.5 + 0.25, 79 + k % 6)]
    notes = _notes(rows)
    right = split_hands(notes)
    late = notes[:, 0] > 5.0  # after the hands have settled
    assert not right[late & (notes[:, 2] < 70)].any()
    assert right[late & (notes[:, 2] > 75)].all()


def test_empty():
    assert split_hands(np.zeros((0, 4))).shape == (0,)
