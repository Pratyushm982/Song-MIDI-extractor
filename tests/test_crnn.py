"""Phase 12: our own CQT + CRNN: shapes, size, pitch alignment, loss, chunked inference."""

from pathlib import Path

import numpy as np
import pytest
import torch

from songmidi.audio.features import CQT
from songmidi.inference.crnn_runner import CRNNTranscriber
from songmidi.models.crnn import HarmonicCRNN, HarmonicStack, OwnCRNN, crnn_loss
from songmidi.train.loop import fit
from songmidi.types import FPS, HOP_LENGTH, SAMPLE_RATE


def tone(freq: float, seconds: float = 1.0) -> torch.Tensor:
    t = np.arange(int(seconds * SAMPLE_RATE)) / SAMPLE_RATE
    return torch.tensor(0.5 * np.sin(2 * np.pi * freq * t), dtype=torch.float32)[None]


@pytest.mark.parametrize("midi", [21, 60, 69, 108])
def test_cqt_peaks_on_the_played_key(midi: int) -> None:
    c = CQT()
    spec = c(tone(440.0 * 2 ** ((midi - 69) / 12)))
    assert spec.shape == (1, SAMPLE_RATE // HOP_LENGTH, 352)
    assert int(spec[0, 30].argmax()) == 4 * (midi - 21)  # 4 bins per key, A0 = bin 0


def test_cqt_frames_match_labels() -> None:
    assert CQT()(torch.zeros(2, 160_000)).shape == (2, 625, 352)  # samples // hop, like the rolls


def test_model_size_and_shapes() -> None:
    net = OwnCRNN()
    n = sum(p.numel() for p in net.parameters())
    print(f"own_crnn params: {n / 1e6:.2f}M")
    assert n <= 10_000_000  # D6
    out = net(torch.randn(2, 32_000))
    assert set(out) == {"onset", "offset", "frame", "velocity"}
    assert all(v.shape == (2, 125, 88) for v in out.values())
    assert 0 <= float(out["velocity"].min()) and float(out["velocity"].max()) <= 1


def test_loss_is_finite_and_trains_every_head() -> None:
    net = OwnCRNN()
    out = net(torch.randn(2, 32_000))
    tgt = {k: torch.zeros(2, 125, 88) for k in ("onset", "offset", "frame", "velocity")}
    tgt["onset"][:, 10, 40] = tgt["frame"][:, 10:30, 40] = 1
    tgt["velocity"][:, 10, 40] = 0.7
    loss, parts = crnn_loss(out, tgt)
    assert torch.isfinite(loss) and set(parts) == {f"loss_{k}" for k in tgt}
    loss.backward()
    for name in ("onset", "offset", "frame", "velocity", "acoustic"):
        grads = [p.grad for p in getattr(net, name).parameters()]
        assert all(g is not None and torch.isfinite(g).all() for g in grads), name


def test_runner_covers_the_whole_song_in_chunks() -> None:
    runner = CRNNTranscriber(net=OwnCRNN(), device="cpu")
    audio = np.random.default_rng(0).normal(0, 0.1, int(25.3 * SAMPLE_RATE)).astype(np.float32)
    pred = runner.transcribe(audio, SAMPLE_RATE)  # 25.3 s = one full 20 s chunk + a padded one
    assert pred.onset.shape == (len(audio) // HOP_LENGTH, 88) and pred.fps == FPS
    assert pred.velocity.max() <= 127 and 0 <= pred.frame.min() <= pred.frame.max() <= 1


def test_fit_stops_at_the_time_limit(tmp_path: Path) -> None:
    net = torch.nn.Linear(1, 1)
    batches = iter(lambda: {"x": torch.ones(4, 1)}, None)
    stage = {"steps": 10**9, "lr": 0.01, "eval_every": 10**9, "log_every": 10**9,
             "max_hours": 0.5 / 3600, "amp": False}
    res = fit(net, batches, lambda b: net(b["x"]), lambda o, b: (o.pow(2).mean(), {}), stage,
              tmp_path / "ck", tmp_path / "log", save_best=lambda p: None,
              echo=lambda s: None)
    assert 0 < res["steps"] < 10**9


def test_recentre_makes_the_tuned_threshold_act_at_half() -> None:
    from songmidi.inference.base import FramePredictions
    from songmidi.inference.crnn_runner import recentre
    from songmidi.pipeline.postprocess import decode_notes

    rng = np.random.default_rng(0)
    p = rng.random((400, 88)).astype(np.float32) ** 4  # mostly low, some peaks
    r = recentre(p, 0.3)
    order = np.argsort(p.ravel())
    assert np.all(np.diff(r.ravel()[order]) >= 0)  # monotonic: peaks stay peaks
    assert np.allclose(recentre(np.array([0.3], np.float32), 0.3), 0.5)
    vel = np.full_like(p, 64.0)
    tuned = decode_notes(FramePredictions(p, p, p, vel, FPS), thr_onset=0.3, thr_frame=0.3)
    shifted = decode_notes(FramePredictions(r, r, p, vel, FPS), thr_frame=0.5)
    # same onsets (start times and pitches); only the sub-frame refinement may differ slightly
    assert len(tuned) == len(shifted)
    tuned, shifted = (n[np.lexsort((n[:, 0], n[:, 2]))] for n in (tuned, shifted))  # by pitch
    assert np.array_equal(tuned[:, 2], shifted[:, 2])
    assert np.abs(tuned[:, 0] - shifted[:, 0]).max() < 1 / FPS


def test_harmonic_stack_lines_up_a_tone_with_its_fundamental() -> None:
    """A4 must peak at A4's bin in the h=1 channels, and (being harmonic 2 of A3) at A3's bin
    in the h=2 channels, for both CQTs."""
    stack, t, a4 = HarmonicStack(), 30, 4 * (69 - 21)
    x = stack(tone(440.0))
    h = len(stack.HARMONICS)
    assert x.shape == (1, 2 * h, SAMPLE_RATE // HOP_LENGTH, 352)
    for cqt in (0, h):
        assert abs(int(x[0, cqt + stack.HARMONICS.index(1), t].argmax()) - a4) <= 1
        assert abs(int(x[0, cqt + stack.HARMONICS.index(2), t].argmax()) - (a4 - 48)) <= 1


def test_v2_size_shapes_and_gradients() -> None:
    net = HarmonicCRNN()
    n = sum(p.numel() for p in net.parameters())
    print(f"own_crnn_v2 params: {n / 1e6:.2f}M")
    assert n <= 10_000_000  # D6
    out = net(torch.randn(2, 32_000))
    assert all(v.shape == (2, 125, 88) for v in out.values())
    tgt = {k: torch.zeros(2, 125, 88) for k in out}
    tgt["onset"][:, 10, 40] = tgt["frame"][:, 10:30, 40] = 1
    tgt["velocity"][:, 10, 40] = 0.7
    crnn_loss(out, tgt)[0].backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters())


def test_checkpoints_of_both_architectures_load(tmp_path: Path) -> None:
    from songmidi.inference.crnn_runner import load_crnn

    torch.save({"model": OwnCRNN().state_dict(), "params": {}}, tmp_path / "v1.pt")  # no "arch"
    torch.save({"model": HarmonicCRNN().state_dict(), "params": {}, "arch": "harmonic"},
               tmp_path / "v2.pt")
    assert isinstance(load_crnn(tmp_path / "v1.pt", "cpu")[0], OwnCRNN)
    assert isinstance(load_crnn(tmp_path / "v2.pt", "cpu")[0], HarmonicCRNN)


def test_soft_rolls_decode_back_to_the_notes() -> None:
    from songmidi.data.labels import notes_to_soft_rolls
    from songmidi.inference.base import FramePredictions
    from songmidi.pipeline.postprocess import decode_notes

    notes = np.array([[0.5, 1.0, 60, 80], [0.5, 1.5, 64, 40], [1.2, 1.6, 60, 100]])
    r = notes_to_soft_rolls(notes, 125)
    assert r["velocity"].dtype == np.float32 and r["velocity"].max() <= 1
    est = decode_notes(FramePredictions(r["onset"], r["frame"], r["offset"],
                                        r["velocity"] * 127 + 0.01, FPS))
    assert np.array_equal(est[:, 2:], notes[:, 2:])
    assert np.abs(est[:, :2] - notes[:, :2]).max() < 2 / FPS


def test_lr_by_time_and_ema(tmp_path: Path) -> None:
    net = torch.nn.Linear(1, 1)
    ema = torch.optim.swa_utils.AveragedModel(
        net, multi_avg_fn=torch.optim.swa_utils.get_ema_multi_avg_fn(0.9))
    stage = {"steps": 10**9, "lr": 0.01, "eval_every": 10**9, "log_every": 50,
             "max_hours": 1.0 / 3600, "amp": False, "lr_by_time": True}
    fit(net, iter(lambda: {"x": torch.ones(4, 1)}, None), lambda b: net(b["x"]),
        lambda o, b: (o.pow(2).mean(), {}), stage, tmp_path / "ck", tmp_path / "log",
        save_best=lambda p: None, ema=ema, echo=lambda s: None)
    lr = [float(r.split(",")[2]) for r in
          (tmp_path / "log" / "train.csv").read_text().splitlines()[1:]]
    assert lr[-1] < 0.1 * lr[0]  # decayed with the clock although steps barely moved
    assert int(ema.n_averaged) > 0
