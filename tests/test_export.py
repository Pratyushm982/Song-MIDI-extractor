import mido
import numpy as np
import pretty_midi
import pytest

from songmidi.pipeline.export import beats_per_bar, tempo_map, write_midi


def _song(rng):
    # ~100 bpm with drift, 3/4, first downbeat on the 2nd beat (one pickup beat)
    beats = np.cumsum(rng.uniform(0.55, 0.65, 60)) + 0.37
    downbeats = beats[1::3]
    on = np.sort(rng.uniform(0.0, beats[-1] + 2.0, 300))  # some notes before/after the beats
    notes = np.stack([on, on + rng.uniform(0.05, 1.5, 300), rng.integers(21, 109, 300),
                      rng.integers(1, 128, 300)], axis=1)
    for p in np.unique(notes[:, 2]):  # no same-pitch overlaps, as decode_notes guarantees
        i = np.flatnonzero(notes[:, 2] == p)
        notes[i[:-1], 1] = np.minimum(notes[i[:-1], 1], notes[i[1:], 0] - 0.01)
    notes = notes[notes[:, 1] - notes[:, 0] > 0.005]
    return notes, notes[:, 2] >= 60, beats, downbeats


def test_contract_tracks_tempo_and_time_signature(tmp_path):
    notes, right, beats, downbeats = _song(np.random.default_rng(0))
    path = write_midi(tmp_path / "x.mid", notes, right, beats, downbeats, "songmidi model=t")
    mid = mido.MidiFile(path)
    assert mid.type == 1
    assert [t.name for t in mid.tracks] == ["Right Hand", "Left Hand"]
    msgs = list(mid.tracks[0])
    ts = [m for m in msgs if m.type == "time_signature"]
    assert len(ts) == 1 and (ts[0].numerator, ts[0].denominator) == (3, 4)
    assert sum(m.type == "set_tempo" for m in msgs) == len(beats)  # pickup + one per beat gap
    assert any(m.type == "text" and m.text.startswith("songmidi") for m in msgs)
    chans = {m.channel for t, ch in zip(mid.tracks, (0, 1), strict=True) for m in t
             if m.type == "note_on" and m.channel == ch}
    assert chans == {0, 1}


def test_round_trip_times_within_5ms(tmp_path):
    notes, right, beats, downbeats = _song(np.random.default_rng(1))
    path = write_midi(tmp_path / "x.mid", notes, right, beats, downbeats, "t")
    pm = pretty_midi.PrettyMIDI(str(path))
    for inst, mask in zip(pm.instruments, (right, ~right), strict=True):
        got = np.array(sorted((n.start, n.end, n.pitch) for n in inst.notes))
        want = np.array(sorted(map(tuple, notes[mask][:, :3])))
        assert len(got) == len(want)
        assert np.abs(got[:, :2] - want[:, :2]).max() < 0.005
        assert (got[:, 2] == want[:, 2]).all()


def test_first_downbeat_is_a_bar_line(tmp_path):
    notes, right, beats, downbeats = _song(np.random.default_rng(2))
    path = write_midi(tmp_path / "x.mid", notes, right, beats, downbeats, "t")
    pm = pretty_midi.PrettyMIDI(str(path))
    bars = pm.get_downbeats()
    assert np.abs(bars - downbeats[0]).min() < 0.002
    assert np.abs(pm.get_beats()[:len(beats) + 5] - beats[0]).min() < 0.002


def test_no_beats_falls_back_to_120bpm_4_4():
    secs, ticks, bpb = tempo_map(np.array([]), np.array([]))
    assert bpb == 4 and (ticks[1] - ticks[0]) / (secs[1] - secs[0]) == pytest.approx(960)


def test_beats_per_bar():
    beats = np.arange(40) * 0.5
    assert beats_per_bar(beats, beats[::4]) == 4
    assert beats_per_bar(beats, beats[::3]) == 3
