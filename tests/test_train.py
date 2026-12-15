import numpy as np
import torch

from songmidi.data.labels import notes_to_hft_labels
from songmidi.train.loop import lr_lambda
from songmidi.train.losses import hft_loss
from songmidi.train.resources import check_budget
from songmidi.types import FPS


def test_hft_labels_soft_onset_velocity_and_frames():
    f_on, f_mid, f_end = 64, 96, 128  # exact frame times; 2nd note starts where the 1st ends
    notes = np.array([[f_on / FPS, f_mid / FPS, 60, 80], [f_mid / FPS, f_end / FPS, 60, 70]])
    lab = notes_to_hft_labels(notes, 200)
    k = 60 - 21
    on = lab["onset"][:, k]
    assert on[f_on] == 1.0 and 0 < on[f_on - 2] < on[f_on - 1] < 1.0
    assert on[f_on + 3] == 0 and on[f_on - 3] == 0  # 3-frame (50 ms) triangle
    assert lab["velocity"][f_on, k] == 80 and lab["velocity"][f_on + 1, k] == 80
    assert lab["velocity"][f_on + 2, k] == 0  # onset value 1/3 < 0.5
    assert lab["frame"][f_on:f_end + 1, k].all() and not lab["frame"][f_on - 1, k]
    assert lab["offset"][f_mid, k] == 0  # hidden by the same-pitch onset at that time
    assert lab["offset"][f_end, k] == 1.0


def test_hft_labels_window_shift_matches_absolute():
    notes = np.array([[3.0, 3.4, 50, 64]])
    full = notes_to_hft_labels(notes, 400)
    win = notes_to_hft_labels(notes, 100, start=128 / FPS)
    assert np.allclose(full["onset"][128:228], win["onset"])
    assert np.array_equal(full["velocity"][128:228], win["velocity"])


def test_hft_loss_is_finite_and_lower_for_perfect_outputs():
    b, t = 2, 8
    tgt = {"onset": torch.zeros(b, t, 88), "offset": torch.zeros(b, t, 88),
           "frame": torch.zeros(b, t, 88), "velocity": torch.zeros(b, t, 88, dtype=torch.long)}
    tgt["onset"][0, 3, 10] = tgt["frame"][0, 3:6, 10] = 1.0
    tgt["velocity"][0, 3, 10] = 90

    def outputs(good: bool):
        p = {k: (v if good else torch.full_like(v, 0.5)) for k, v in tgt.items() if k != "velocity"}
        vel = torch.zeros(b, t, 88, 128)
        if good:
            vel.scatter_(-1, tgt["velocity"].unsqueeze(-1), 20.0)
        o = (p["onset"], p["offset"], p["frame"], vel)
        return (*o, None, *o)

    good, _ = hft_loss(outputs(True), tgt)
    bad, parts = hft_loss(outputs(False), tgt)
    assert torch.isfinite(good) and good < 0.01 < bad
    assert set(parts) >= {"onset_a", "velocity_b"}


def test_lr_schedule_warms_up_then_decays():
    f = lr_lambda(10, 100)
    assert f(0) < f(9) == 1.0 and f(50) < 1.0 and abs(f(100) - 0.05) < 1e-6


def test_budget_refuses_laptop_training_and_clamps_overfit(monkeypatch):
    import songmidi.train.resources as r

    monkeypatch.setattr(r, "ON_KAGGLE", False)
    stage = {"batch_size": 8, "num_workers": 4}
    try:
        check_budget(stage, 5_000_000, overfit_test=False, allow_laptop=False)
        raise AssertionError("should refuse")
    except RuntimeError:
        pass
    got = check_budget(stage, 5_000_000, overfit_test=True, allow_laptop=False, echo=lambda s: None)
    assert got["batch_size"] == 2 and got["num_workers"] == 2
    try:
        check_budget(stage, 20_000_000, overfit_test=True, allow_laptop=False)
        raise AssertionError("should refuse big model")
    except RuntimeError:
        pass


def test_fused_attention_matches_original_formula():
    from songmidi.models.hft.model import MultiHeadAttentionLayer

    torch.manual_seed(0)
    layer = MultiHeadAttentionLayer(64, 4, 0.1, "cpu").eval()
    q, k = torch.randn(2, 10, 64), torch.randn(2, 12, 64)
    x, _ = layer(q, k, k)
    Q = layer.fc_q(q).view(2, -1, 4, 16).permute(0, 2, 1, 3)
    K = layer.fc_k(k).view(2, -1, 4, 16).permute(0, 2, 1, 3)
    V = layer.fc_v(k).view(2, -1, 4, 16).permute(0, 2, 1, 3)
    ref = torch.softmax(Q @ K.transpose(-1, -2) / 4.0, -1) @ V  # Sony's original
    ref = layer.fc_o(ref.permute(0, 2, 1, 3).reshape(2, -1, 64))
    assert torch.allclose(x, ref, atol=1e-5)


def test_stage_freeze_patterns_match_real_model():
    from pathlib import Path

    import pytest
    import yaml

    from songmidi.train.hft import freeze, load_net

    ck = Path("checkpoints/hft_pretrained/hft_maestro.pt")
    if not ck.exists():
        pytest.skip("pretrained checkpoint not downloaded")
    cfg = yaml.safe_load(Path("configs/train/hft_finetune.yaml").read_text(encoding="utf-8"))
    net, _ = load_net(ck, torch.device("cpu"))
    for stage in cfg["stages"]:
        trainable, n_all = freeze(net, stage.get("freeze", []))
        assert (trainable < n_all) == bool(stage.get("freeze"))
    with pytest.raises(ValueError):
        freeze(net, ["^no_such_module\\."])
