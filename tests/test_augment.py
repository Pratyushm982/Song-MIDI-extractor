import csv

import numpy as np

from songmidi.data.augment import add_noise, eq_tilt, mp3_roundtrip, random_augment, reverb, room_ir
from songmidi.data.render import plan_pieces
from songmidi.types import SAMPLE_RATE

SR = SAMPLE_RATE


def _clicks(seconds=3.0, at=(0.3, 1.1, 2.0)):
    x = np.zeros(int(seconds * SR), np.float32)
    for t in at:
        i = int(t * SR)
        x[i:i + 400] = 0.5 * np.sin(np.arange(400) * 0.35)
    return x


def _first_onset(x, thr=0.05):
    return int(np.flatnonzero(np.abs(x) > thr * np.abs(x).max())[0])


def test_effects_keep_length_and_timing():
    rng = np.random.default_rng(0)
    x = _clicks()
    for y in (reverb(x, room_ir(rng, 1.0), 0.5), eq_tilt(x, -6), eq_tilt(x, 6),
              add_noise(x, rng, 30), mp3_roundtrip(x)):
        assert len(y) == len(x) and np.isfinite(y).all()
        assert abs(_first_onset(y) - _first_onset(x)) <= 16  # 1 ms


def test_noise_level_matches_snr():
    rng = np.random.default_rng(1)
    x = np.sin(np.arange(SR) * 0.05)
    noise = add_noise(x, rng, 20) - x
    snr = 10 * np.log10(np.mean(x**2) / np.mean(noise**2))
    assert abs(snr - 20) < 0.5


def test_random_augment_is_reproducible_and_bounded():
    x = _clicks()
    a = random_augment(x, np.random.default_rng(7))
    b = random_augment(x, np.random.default_rng(7))
    assert np.array_equal(a, b) and len(a) == len(x)
    assert np.abs(a).max() <= 1.0 + 1e-6


def _fake_manifest(tmp_path):
    path = tmp_path / "manifest.csv"
    with path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["split", "id", "audio", "midi", "duration"])
        for split, n in (("train", 30), ("validation", 10), ("test", 25)):
            for i in range(n):
                w.writerow([split, f"{split}{i:02d}", f"a/{i}.flac", f"m/{split}{i}.midi", 600])
    return path


def test_train_and_robust_test_share_no_font_and_no_piece(tmp_path):
    cfg = {"maestro_manifest": str(_fake_manifest(tmp_path)), "seed": 0,
           "train_fonts": ["upright_kw", "ydp_grand", "fm_piano1", "fm_piano2"],
           "test_fonts": ["salamander", "old_piano_fb"],
           "splits": {"train": 2, "validation": 1, "test": 20}}
    jobs = plan_pieces(cfg)
    by = {s: [j for j in jobs if j["split"] == s] for s in ("train", "validation", "test")}
    assert len(by["train"]) == 12 and len(by["validation"]) == 6 and len(by["test"]) == 20
    fit = by["train"] + by["validation"]
    assert not {j["font"] for j in fit} & {j["font"] for j in by["test"]}
    assert not {j["piece"]["midi"] for j in fit} & {j["piece"]["midi"] for j in by["test"]}
    assert all(j["augmented"] for j in by["test"]) and not any(j["augmented"] for j in by["train"])
    assert {j["font"] for j in by["test"]} == {"salamander", "old_piano_fb"}
