"""Our own transcription model (Phase 12): a compact Onsets-and-Frames-style CRNN.

audio -> CQT (88 keys x 4 bins) -> shared conv stack (pools frequency 352 -> 88) -> per-frame
features, then:
  onset    = BiGRU -> 88 sigmoid      (where notes start)
  offset   = BiGRU -> 88 sigmoid      (where notes end)
  frame    = BiGRU over [acoustic frame guess, onset, offset] -> 88 sigmoid
             (onset-conditioned frames, as in Onsets and Frames: a note is only "on" after a
             detected onset, which removes most spurious sustained notes)
  velocity = linear -> 88, read at onsets
"""

from __future__ import annotations

import torch
from torch import nn

from songmidi.audio.features import CQT
from songmidi.types import N_KEYS


class ConvStack(nn.Module):
    def __init__(self, n_bins: int, channels: int, out: int, dropout: float) -> None:
        super().__init__()
        c = channels

        def block(i: int, o: int) -> list[nn.Module]:
            return [nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU()]

        self.conv = nn.Sequential(
            *block(1, c), *block(c, c), nn.MaxPool2d((1, 2)), nn.Dropout(dropout / 2),
            *block(c, 2 * c), nn.MaxPool2d((1, 2)), nn.Dropout(dropout / 2),
        )
        self.fc = nn.Sequential(nn.Linear(2 * c * (n_bins // 4), out), nn.ReLU(),
                                nn.Dropout(dropout))

    def forward(self, spec: torch.Tensor) -> torch.Tensor:
        """[B, T, F] -> [B, T, out]"""
        x = self.conv(spec[:, None])  # [B, C, T, F/4]
        b, c, t, f = x.shape
        return self.fc(x.permute(0, 2, 1, 3).reshape(b, t, c * f))


class BiGRUHead(nn.Module):
    def __init__(self, inp: int, hidden: int) -> None:
        super().__init__()
        self.gru = nn.GRU(inp, hidden, batch_first=True, bidirectional=True)
        self.out = nn.Linear(2 * hidden, N_KEYS)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.out(self.gru(x)[0])


class OwnCRNN(nn.Module):
    def __init__(self, channels: int = 48, features: int = 512, hidden: int = 128,
                 dropout: float = 0.25, max_len: int = 4096) -> None:
        super().__init__()
        self.cqt = CQT(max_len=max_len)
        n = self.cqt.n_bins
        self.acoustic = ConvStack(n, channels, features, dropout)
        self.onset = BiGRUHead(features, hidden)
        self.offset = BiGRUHead(features, hidden)
        self.frame_acoustic = nn.Linear(features, N_KEYS)
        self.frame = BiGRUHead(3 * N_KEYS, hidden)
        self.velocity = nn.Linear(features, N_KEYS)
        # Start the note heads at "mostly off" (onsets ~0.3%, frames ~3% of key-frames), so the
        # first steps learn notes instead of the base rate.
        for head, p in ((self.onset.out, 0.003), (self.offset.out, 0.003),
                        (self.frame.out, 0.03), (self.frame_acoustic, 0.03)):
            nn.init.constant_(head.bias, float(torch.logit(torch.tensor(p))))

    def forward(self, audio: torch.Tensor) -> dict[str, torch.Tensor]:
        """audio [B, samples] at 16 kHz -> logits [B, frames, 88] for onset/offset/frame and
        velocity in [0, 1] (sigmoid), frames = samples // HOP_LENGTH."""
        with torch.autocast(audio.device.type, enabled=False):  # CQT in fp32 (AMP-safe)
            spec = self.cqt(audio.float())
        # fixed scale, not BatchNorm: per-bin batch statistics depend on which notes happen to
        # play in the batch, and the model learned to lean on them (eval-mode outputs collapsed)
        spec = (spec + 7.0) / 1.5  # log-CQT: silence ~ -8.5, sounding keys ~ -5.5
        a = self.acoustic(spec)
        onset = self.onset(a)
        offset = self.offset(a)
        cond = torch.cat([torch.sigmoid(self.frame_acoustic(a)),
                          torch.sigmoid(onset).detach(), torch.sigmoid(offset).detach()], dim=-1)
        return {"onset": onset, "offset": offset, "frame": self.frame(cond),
                "velocity": torch.sigmoid(self.velocity(a))}


def crnn_loss(out: dict[str, torch.Tensor], tgt: dict[str, torch.Tensor],
              onset_weight: float = 1.0) -> tuple[torch.Tensor, dict[str, float]]:
    """BCE for onset/offset/frame; velocity as MSE only where a note starts (as in O&F)."""
    bce = nn.functional.binary_cross_entropy_with_logits
    parts = {k: bce(out[k].float(), tgt[k]) for k in ("onset", "offset", "frame")}
    on = tgt["onset"]
    sq = (out["velocity"].float() - tgt["velocity"]) ** 2
    parts["velocity"] = (sq * on).sum() / on.sum().clamp(min=1)
    loss = onset_weight * parts["onset"] + parts["offset"] + parts["frame"] + parts["velocity"]
    return loss, {f"loss_{k}": float(v.detach()) for k, v in parts.items()}
