"""Phase 12: our own CQT + CRNN: shapes, size, pitch alignment, loss, chunked inference."""

from pathlib import Path

import numpy as np
import pytest
import torch

from songmidi.audio.features import CQT
from songmidi.inference.crnn_runner import CRNNTranscriber
from songmidi.models.crnn import OwnCRNN, crnn_loss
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
