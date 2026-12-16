"""Phase 11: hand labels, features, model and pipeline fallback."""

from pathlib import Path

import numpy as np
import pytest
import torch

from songmidi.data.hands_data import performance_labels, piece_split, staff_by_id
from songmidi.models.hands import N_FEATS, HandsGRU, note_features, predict_right
from songmidi.pipeline.hands_model import get_hand_splitter
from songmidi.train.hands import accuracy, augment, make_batch

ASAP = Path("data/raw/asap/Bach/Fugue/bwv_846")


def chords() -> np.ndarray:
    # C3+C4 together, then E4 alone, then a G2 low note
    return np.array([[0.0, 0.5, 48, 60], [0.01, 0.5, 60, 70], [0.5, 1.0, 64, 70],
                     [1.0, 2.0, 43, 50]], dtype=np.float32)


def test_features() -> None:
    pitch, f = note_features(chords())
    assert pitch.tolist() == [27, 39, 43, 22]
    assert f.shape == (4, N_FEATS) and np.isfinite(f).all()
    assert f[:2, 5].tolist() == [2 / 8, 2 / 8]  # chord of two
    assert f[:2, 6].tolist() == [0.0, 1.0]  # low and high note of the chord
    assert f[2, 5] == 1 / 8


def test_model_is_small_and_predicts_every_note() -> None:
    net = HandsGRU()
    assert sum(p.numel() for p in net.parameters()) < 1_000_000  # plan: <= 1M params
    right = predict_right(net, chords())
    assert right.shape == (4,) and right.dtype == bool
    assert predict_right(net, np.zeros((0, 4), np.float32)).shape == (0,)


def test_batch_masks_padding_and_unknown_labels() -> None:
    b = make_batch([(chords(), np.array([0, 1, 1, -1], np.int8)),
                    (chords()[:2], np.array([0, 1], np.int8))])
    assert b["pitch"].shape == (2, 4)
    assert b["label"][1, 2:].tolist() == [-1.0, -1.0]
    assert torch.isfinite(HandsGRU()(b["pitch"], b["feats"])).all()


def test_augment_keeps_order_and_range() -> None:
    rng = np.random.default_rng(1)
    n = augment(chords(), rng)
    assert (np.diff(n[:, 0]) >= 0).all() and (n[:, 1] > n[:, 0]).all()
    assert n[:, 2].min() >= 21 and n[:, 2].max() <= 108


def test_accuracy_ignores_unlabelled() -> None:
    lab = np.array([1, 0, -1], np.int8)
    assert accuracy([np.array([True, True, False])], [(np.zeros((3, 4)), lab)]) == 0.5


def test_split_is_by_piece_and_stable() -> None:
    assert piece_split("Bach", "Fugue_bwv_846") == piece_split("Bach", "Fugue_bwv_846")
    splits = {piece_split("X", f"piece {i}") for i in range(200)}
    assert splits == {"train", "valid", "test"}


def test_pipeline_falls_back_to_rules_without_checkpoint(tmp_path: Path) -> None:
    name, fn = get_hand_splitter("model", tmp_path / "missing.pt", echo=lambda s: None)
    assert name == "rule" and fn(chords()).shape == (4,)


@pytest.mark.skipif(not ASAP.exists(), reason="ASAP not downloaded (data/raw/asap)")
def test_asap_labels_follow_the_staff() -> None:
    staffs = staff_by_id(ASAP / "xml_score.musicxml")
    align = ASAP / "Shi05M_note_alignments/note_alignment.tsv"
    notes, labels = performance_labels(ASAP / "Shi05M.mid", align, staffs)
    assert len(notes) == len(labels) and (np.diff(notes[:, 0]) >= 0).all()
    assert (labels >= 0).mean() > 0.95
    lab = labels >= 0
    right_mean = notes[lab & (labels == 1), 2].mean()
    left_mean = notes[lab & (labels == 0), 2].mean()
    assert right_mean > left_mean + 7  # treble staff sits well above the bass staff
