"""Model input features: log-mel and our own CQT (Phase 12), both one frame per HOP_LENGTH."""

from __future__ import annotations

import math

import numpy as np
import torch
import torchaudio

from songmidi.types import HOP_LENGTH, SAMPLE_RATE


class LogMel(torch.nn.Module):
    """Waveform [B, samples] -> log-mel [B, frames, n_mels], one frame per HOP_LENGTH samples."""

    def __init__(self, n_mels: int = 256, n_fft: int = 2048, f_min: float = 30.0,
                 f_max: float = 8000.0) -> None:
        super().__init__()
        self.mel = torchaudio.transforms.MelSpectrogram(
            sample_rate=SAMPLE_RATE, n_fft=n_fft, hop_length=HOP_LENGTH,
            f_min=f_min, f_max=f_max, n_mels=n_mels, center=True, power=2.0,
        )

    def forward(self, audio: torch.Tensor) -> torch.Tensor:
        # center=True gives samples // hop + 1 frames; drop the last so frames == samples // hop
        spec = self.mel(audio)[..., :-1]
        return torch.log(spec + 1e-6).transpose(-1, -2)


class CQT(torch.nn.Module):
    """Constant-Q transform written as one strided convolution (no extra library).

    Bin k is centred on f_k = f_min * 2^(k / bins_per_octave); with 4 bins per semitone from A0,
    every 4th bin sits on a piano key. Each bin is a Hann-windowed complex sinusoid whose
    length Q * sr / f_k keeps the bandwidth proportional to the frequency. shortcut: kernels
    are capped at max_len samples (0.26 s), so the lowest ~1.5 octaves have coarser resolution
    than a true CQT; their harmonics carry the pitch. Lift the cap if bass notes suffer.

    Waveform [B, samples] -> log magnitude [B, frames, n_bins], frames = samples // hop.
    """

    def __init__(self, f_min: float = 27.5, bins_per_octave: int = 48, n_bins: int = 352,
                 max_len: int = 4096, sample_rate: int = SAMPLE_RATE,
                 hop: int = HOP_LENGTH) -> None:
        super().__init__()
        q = 1.0 / (2 ** (1.0 / bins_per_octave) - 1)
        kernels = np.zeros((2 * n_bins, 1, max_len), dtype=np.float32)
        self.freqs = f_min * 2.0 ** (np.arange(n_bins) / bins_per_octave)
        if self.freqs[-1] >= sample_rate / 2:
            raise ValueError("top CQT bin is above the Nyquist frequency")
        for k, f in enumerate(self.freqs):
            n = min(max_len, int(math.ceil(q * sample_rate / f)))
            t = (np.arange(n) - (n - 1) / 2) / sample_rate
            win = np.hanning(n) / n  # 1/n: a sine gives about the same value in every bin
            a = (max_len - n) // 2  # centre every kernel in the max_len window
            kernels[k, 0, a:a + n] = win * np.cos(2 * np.pi * f * t)
            kernels[n_bins + k, 0, a:a + n] = win * np.sin(2 * np.pi * f * t)
        self.register_buffer("kernels", torch.from_numpy(kernels), persistent=False)
        self.n_bins, self.hop, self.max_len = n_bins, hop, max_len

    def forward(self, audio: torch.Tensor) -> torch.Tensor:
        n_frames = audio.shape[-1] // self.hop
        x = torch.nn.functional.pad(audio[:, None].float(), (self.max_len // 2, self.max_len // 2))
        y = torch.nn.functional.conv1d(x, self.kernels, stride=self.hop)[..., :n_frames]
        mag = torch.sqrt(y[:, : self.n_bins] ** 2 + y[:, self.n_bins:] ** 2 + 1e-12)
        return torch.log(mag + 1e-4).transpose(1, 2)
