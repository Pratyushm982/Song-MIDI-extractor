"""Model input features. Log-mel now; CQT arrives with the own model (Phase 12)."""

from __future__ import annotations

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


def cqt(*_args, **_kwargs):
    raise NotImplementedError("CQT front end is built in Phase 12")
