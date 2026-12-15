"""Pretrained hFT-Transformer as a Transcriber (same features and chunking as Sony's amt.py)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torchaudio

from songmidi.audio.io import to_mono_resampled
from songmidi.inference.base import FramePredictions
from songmidi.models.hft import CONFIG, convert_checkpoint, load_pretrained

CKPT_DIR = Path("checkpoints/hft_pretrained")
OFFICIAL = CKPT_DIR / "raw/checkpoint/MAESTRO-V3"


class HFTTranscriber:
    name = "hft_pretrained"

    def __init__(self, ckpt: Path = CKPT_DIR / "hft_maestro.pt", batch_size: int = 4,
                 device: str | None = None, net: torch.nn.Module | None = None,
                 name: str | None = None) -> None:
        """net: use an in-memory network (validation during training) instead of ckpt."""
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.name = name or self.name
        if net is not None:
            self.net = net
        else:
            if not ckpt.exists():
                if ckpt != CKPT_DIR / "hft_maestro.pt":
                    raise FileNotFoundError(f"{ckpt} missing (train it on Kaggle, Phase 6)")
                convert_checkpoint(OFFICIAL / "model_016_003.pkl", OFFICIAL / "parameter.json",
                                   ckpt)
            self.net = load_pretrained(ckpt, self.device)
        self.batch_size = batch_size
        self.mel = torchaudio.transforms.MelSpectrogram(
            sample_rate=CONFIG["sr"], n_fft=CONFIG["n_fft"], win_length=CONFIG["n_fft"],
            hop_length=CONFIG["hop"], pad_mode="constant", n_mels=CONFIG["n_mels"],
            norm="slaney",
        ).to(self.device)
        self.min_value = float(np.log(CONFIG["log_offset"]))

    @torch.no_grad()
    def transcribe(self, audio: np.ndarray, sr: int) -> FramePredictions:
        wave = torch.from_numpy(to_mono_resampled(audio, sr, CONFIG["sr"])).to(self.device)
        feat = torch.log(self.mel(wave) + CONFIG["log_offset"])  # [n_mels, T]
        n, m, t = CONFIG["num_frame"], CONFIG["margin"], feat.shape[1]
        n_chunks = -(-t // n)
        padded = torch.full((CONFIG["n_mels"], m + n_chunks * n + m), self.min_value,
                            device=self.device)
        padded[:, m:m + t] = feat
        windows = padded.unfold(1, n + 2 * m, n).permute(1, 0, 2)  # [chunks, n_mels, n+2m]
        outs: list[list[torch.Tensor]] = [[], [], [], []]
        for b in range(0, n_chunks, self.batch_size):
            r = self.net(windows[b:b + self.batch_size].contiguous())
            # second-stage outputs (time-axis transformer), as in Sony's evaluation ("2nd")
            for k, o in enumerate((r[5], r[6], r[7], r[8].argmax(-1).float())):
                outs[k].append(o.reshape(-1, CONFIG["n_note"]).cpu())
        onset, offset, frame, vel = (torch.cat(o)[:t].numpy() for o in outs)
        return FramePredictions(onset=onset, frame=frame, offset=offset, velocity=vel,
                                fps=CONFIG["sr"] / CONFIG["hop"])
