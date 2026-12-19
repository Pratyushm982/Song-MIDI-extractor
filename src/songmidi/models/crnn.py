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

import math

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
    def __init__(self, inp: int, hidden: int, layers: int = 1) -> None:
        super().__init__()
        self.gru = nn.GRU(inp, hidden, layers, batch_first=True, bidirectional=True)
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


class HarmonicStack(nn.Module):
    """Two CQTs of the same audio (long kernels: pitch detail in the bass; short kernels: sharp
    attacks), each shifted by the harmonic series, as channels: [B, samples] -> [B, 2H, T, 352].

    On a log-frequency axis harmonic h sits a fixed number of bins above its fundamental, so
    after shifting, one small conv at a key sees that key's whole harmonic series. That is what
    identifies bass notes, whose fundamental is weak."""

    HARMONICS = (0.5, 1, 2, 3, 4, 5, 6, 7)
    EXTRA = 40  # bins above the top key (up to 7.8 kHz), only used as harmonics

    def __init__(self, long_len: int = 8192, short_len: int = 1024) -> None:
        super().__init__()
        self.n_bins = 4 * N_KEYS
        n = self.n_bins + self.EXTRA
        self.cqts = nn.ModuleList([CQT(n_bins=n, max_len=m) for m in (long_len, short_len)])
        self.shifts = [round(48 * math.log2(h)) for h in self.HARMONICS]

    def forward(self, audio: torch.Tensor) -> torch.Tensor:
        chans = []
        for cqt in self.cqts:
            spec = cqt(audio)
            lo, hi = -min(self.shifts), max(self.shifts)
            spec = nn.functional.pad(spec, (lo, hi), value=math.log(1e-4))  # silence
            chans += [spec[..., lo + s: lo + s + self.n_bins] for s in self.shifts]
        return (torch.stack(chans, 1) + 7.0) / 1.5  # fixed scale, as in OwnCRNN


class HarmonicCRNN(nn.Module):
    """own_crnn_v2: harmonic two-CQT input, a deeper residual conv stack, 2-layer GRUs, and a
    direct per-key path (same weights for every key) added to every head."""

    def __init__(self, channels: int = 48, features: int = 768, hidden: int = 128,
                 layers: int = 2, dropout: float = 0.15) -> None:
        super().__init__()
        c = channels
        self.input = HarmonicStack()

        def block(i: int, o: int) -> nn.Sequential:
            return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU())

        self.conv = nn.Sequential(
            block(2 * len(HarmonicStack.HARMONICS), c), block(c, c), nn.MaxPool2d((1, 2)),
            nn.Dropout(dropout / 2), block(c, 2 * c), nn.MaxPool2d((1, 2)), nn.Dropout(dropout / 2))
        self.res = nn.ModuleList([block(2 * c, 2 * c) for _ in range(2)])
        self.squeeze = nn.Conv2d(2 * c, c, 1)
        self.fc = nn.Sequential(nn.Linear(c * N_KEYS, features), nn.ReLU(), nn.Dropout(dropout))
        # hidden > 128 is ~15x slower per GRU (measured on the RTX 4050), so stack layers instead
        self.onset = BiGRUHead(features, hidden, layers)
        self.offset = BiGRUHead(features, hidden, layers)
        self.frame = BiGRUHead(3 * N_KEYS, hidden, layers)
        self.velocity = nn.Linear(features, N_KEYS)
        self.per_key = nn.Conv2d(2 * c, 4, 1)  # onset, offset, frame, velocity
        for head, p in ((self.onset.out, 0.01), (self.offset.out, 0.01), (self.frame.out, 0.03)):
            nn.init.constant_(head.bias, float(torch.logit(torch.tensor(p))))

    def forward(self, audio: torch.Tensor) -> dict[str, torch.Tensor]:
        """Same contract as OwnCRNN.forward."""
        with torch.autocast(audio.device.type, enabled=False):  # CQT in fp32 (AMP-safe)
            x = self.input(audio.float())
        x = self.conv(x)  # [B, 2C, T, 88]
        for layer in self.res:
            x = x + layer(x)
        key_on, key_off, key_frame, key_vel = self.per_key(x).unbind(1)
        s = self.squeeze(x).permute(0, 2, 1, 3)
        a = self.fc(s.reshape(s.shape[0], s.shape[1], -1))
        onset, offset = self.onset(a) + key_on, self.offset(a) + key_off
        cond = torch.cat([torch.sigmoid(key_frame), torch.sigmoid(onset).detach(),
                          torch.sigmoid(offset).detach()], dim=-1)
        return {"onset": onset, "offset": offset, "frame": self.frame(cond) + key_frame,
                "velocity": torch.sigmoid(self.velocity(a) + key_vel)}


ARCHS: dict[str, type[nn.Module]] = {"crnn": OwnCRNN, "harmonic": HarmonicCRNN}


def crnn_loss(out: dict[str, torch.Tensor], tgt: dict[str, torch.Tensor],
              onset_weight: float = 1.0) -> tuple[torch.Tensor, dict[str, float]]:
    """BCE for onset/offset/frame; velocity as MSE only where a note starts (as in O&F)."""
    bce = nn.functional.binary_cross_entropy_with_logits
    parts = {k: bce(out[k].float(), tgt[k]) for k in ("onset", "offset", "frame")}
    on = (tgt["velocity"] > 0).float()  # the onset frames, also with soft onset labels
    sq = (out["velocity"].float() - tgt["velocity"]) ** 2
    parts["velocity"] = (sq * on).sum() / on.sum().clamp(min=1)
    loss = onset_weight * parts["onset"] + parts["offset"] + parts["frame"] + parts["velocity"]
    return loss, {f"loss_{k}": float(v.detach()) for k, v in parts.items()}
