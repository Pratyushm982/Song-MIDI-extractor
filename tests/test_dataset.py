import csv

import numpy as np
import pretty_midi
import soundfile as sf
import torch

from songmidi.data.dataset import SegmentDataset
from songmidi.data.maestro import select_pieces
from songmidi.types import SAMPLE_RATE


def _make_piece(root, name, seconds):
    (root / "audio").mkdir(exist_ok=True)
    (root / "midi").mkdir(exist_ok=True)
    t = np.arange(int(seconds * SAMPLE_RATE)) / SAMPLE_RATE
    sf.write(root / "audio" / f"{name}.flac", 0.3 * np.sin(2 * np.pi * 440 * t), SAMPLE_RATE)
    pm = pretty_midi.PrettyMIDI()
    piano = pretty_midi.Instrument(program=0)
    for s in np.arange(0, seconds, 0.5):
        piano.notes.append(pretty_midi.Note(velocity=80, pitch=69, start=s, end=s + 0.25))
    pm.instruments.append(piano)
    pm.write(str(root / "midi" / f"{name}.midi"))
    return ["validation", name, f"audio/{name}.flac", f"midi/{name}.midi", seconds]


def _manifest(tmp_path):
    rows = [_make_piece(tmp_path, "a", 5.0), _make_piece(tmp_path, "b", 2.5)]
    path = tmp_path / "manifest.csv"
    with path.open("w", newline="") as f:
        csv.writer(f).writerows([["split", "id", "audio", "midi", "duration"], *rows])
    return path


def test_validation_segments_are_fixed(tmp_path):
    ds = SegmentDataset(_manifest(tmp_path), "validation", segment_seconds=2.048, random=False)
    # piece a: 5 s -> starts 0 and 2.048 s; piece b: 2.5 s -> start 0
    assert len(ds) == 3
    item = ds[0]
    assert item["audio"].shape == (ds.n_samples,)
    assert item["onset"].shape == (ds.n_frames, 88)
    assert item["onset"][:, 69 - 21].sum() == 5  # onsets at 0, .5, 1, 1.5, 2.0 s
    assert torch.equal(ds[1]["audio"], SegmentDataset(
        tmp_path / "manifest.csv", "validation", 2.048, random=False)[1]["audio"])


def test_random_segments_have_fixed_shape(tmp_path):
    ds = SegmentDataset(_manifest(tmp_path), "validation", segment_seconds=4.096, random=True)
    assert len(ds) == 2
    for i in range(2):
        item = ds[i]
        assert item["audio"].shape == (ds.n_samples,)
        assert item["velocity"].shape == (ds.n_frames, 88)


def test_select_pieces_hours_and_all():
    rows = [{"split": s, "audio_filename": f"{s}{i}.wav", "duration": "1800"}
            for s in ("train", "test") for i in range(10)]
    picked = select_pieces(rows, {"test": "all", "train": 2}, seed=0)
    assert sum(r["split"] == "test" for r in picked) == 10
    assert sum(r["split"] == "train" for r in picked) == 4  # 4 x 30 min = 2 h
    assert picked == select_pieces(rows, {"test": "all", "train": 2}, seed=0)
