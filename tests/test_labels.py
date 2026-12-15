import numpy as np
import pretty_midi
import pytest

from songmidi.data.labels import midi_to_notes, notes_to_rolls
from songmidi.types import FPS, MIN_PITCH


def _write_midi(path, notes, pedals=()):
    pm = pretty_midi.PrettyMIDI()
    piano = pretty_midi.Instrument(program=0)
    for start, end, pitch, vel in notes:
        piano.notes.append(pretty_midi.Note(velocity=vel, pitch=pitch, start=start, end=end))
    for t, value in pedals:
        piano.control_changes.append(pretty_midi.ControlChange(64, value, t))
    pm.instruments.append(piano)
    pm.write(str(path))
    return path


def test_known_onsets_land_in_known_cells(tmp_path):
    # C4 (60) at 0.0-0.5 s, A0 (21) at 1.0-1.2 s; at 62.5 fps -> frames 0..31 and 62..75
    path = _write_midi(tmp_path / "a.mid", [(0.0, 0.5, 60, 100), (1.0, 1.2, 21, 64)])
    rolls = notes_to_rolls(midi_to_notes(path), n_frames=100)
    c4, a0 = 60 - MIN_PITCH, 0
    assert np.flatnonzero(rolls["onset"][:, c4]).tolist() == [0]
    assert np.flatnonzero(rolls["onset"][:, a0]).tolist() == [62]
    assert np.flatnonzero(rolls["frame"][:, c4]).tolist() == list(range(0, 31))
    assert np.flatnonzero(rolls["frame"][:, a0]).tolist() == list(range(62, 75))
    assert np.flatnonzero(rolls["offset"][:, c4]).tolist() == [31]
    assert rolls["velocity"][0, c4] == pytest.approx(100 / 127)
    assert rolls["onset"].sum() == 2  # nothing else set


def test_sustain_extends_until_pedal_up_or_next_onset(tmp_path):
    notes = [(0.0, 0.2, 60, 80), (0.0, 0.2, 64, 80), (0.6, 0.8, 64, 80)]
    pedals = [(0.1, 127), (1.0, 0)]
    path = _write_midi(tmp_path / "p.mid", notes, pedals)
    got = {(round(on, 3), int(p)): off for on, off, p, _ in midi_to_notes(path)}
    assert got[(0.0, 60)] == pytest.approx(1.0)  # held to pedal up
    assert got[(0.0, 64)] == pytest.approx(0.6)  # cut at the next E4 onset
    assert got[(0.6, 64)] == pytest.approx(1.0)
    no_pedal = midi_to_notes(path, sustain=False)
    assert no_pedal[:, 1].max() == pytest.approx(0.8)


def test_window_offset_and_out_of_range():
    notes = np.array([[2.0, 3.0, 60, 90], [0.0, 0.1, 10, 90]])  # pitch 10 is below the piano
    rolls = notes_to_rolls(notes, n_frames=int(FPS), start=2.5)
    assert rolls["onset"].sum() == 0  # onset is before the window
    assert rolls["frame"][:, 60 - MIN_PITCH].sum() == round(0.5 * FPS)
