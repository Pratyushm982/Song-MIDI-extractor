"""Separator protocol: mix -> piano stem WAV, cached next to the song in data/library/<id>/.

Backends: BS-RoFormer SW (default, 6 stems incl. piano) and Demucs htdemucs_6s (comparison).
Both work on 44.1 kHz stereo; weights download on first use into checkpoints/separators/.
"""

from __future__ import annotations

import contextlib
import io
from pathlib import Path
from typing import Protocol

import numpy as np
import soundfile as sf
import soxr
import torch

SR = 44_100
WEIGHTS = Path("checkpoints/separators")


class Separator(Protocol):
    name: str

    def separate(self, mix: np.ndarray, sr: int, out_path: Path) -> Path:
        """mix: [samples, 2] float32. Writes the piano stem WAV to out_path."""
        ...


def _stereo_44k(mix: np.ndarray, sr: int) -> np.ndarray:
    if mix.ndim == 1:
        mix = mix[:, None]
    if mix.shape[1] == 1:  # mono -> both separators expect stereo
        mix = np.repeat(mix, 2, axis=1)
    mix = mix[:, :2].astype(np.float32)
    return soxr.resample(mix, sr, SR).astype(np.float32) if sr != SR else mix


class BSRoformerSeparator:
    name = "bs_roformer"

    def __init__(self, device: str = "cuda") -> None:
        from bs_roformer import BSRoformerSession

        self.session = BSRoformerSession(models_dir=str(WEIGHTS / "bs_roformer"), device=device)
        with contextlib.redirect_stdout(io.StringIO()):  # silence its download/progress prints
            self.session.load()
        # shortcut: uses the session's loaded model/config (private attrs); the public API
        # only separates whole folders of WAVs. Upgrade if the package exposes array input.
        self.model, self.cfg, self.device = (self.session._model, self.session._config,
                                             self.session.device)
        self.piano = list(self.cfg.training.instruments).index("piano")

    @torch.no_grad()
    def separate(self, mix: np.ndarray, sr: int, out_path: Path) -> Path:
        """Same chunking, overlap and fades as bs_roformer.utils.demix_track, but only the
        piano stem is kept and it is accumulated in RAM, not VRAM (light mode, D24)."""
        x = torch.from_numpy(_stereo_44k(mix, sr).T.copy())
        size = self.cfg.inference.chunk_size // 2  # ~6.7 s chunks: lower peak VRAM
        step = size // self.cfg.inference.num_overlap
        fade, border = size // 10, size - step
        n = x.shape[1]
        padded = n > 2 * border
        if padded:
            x = torch.nn.functional.pad(x[None], (border, border), mode="reflect")[0]
        total = x.shape[1]
        window = torch.ones(size)
        window[:fade] = torch.linspace(0, 1, fade)
        window[-fade:] = torch.linspace(1, 0, fade)
        out = torch.zeros(2, total)
        count = torch.zeros(total)
        autocast = torch.autocast("cuda") if torch.device(self.device).type == "cuda" \
            else contextlib.nullcontext()
        for i in range(0, total, step):
            part = x[:, i:i + size]
            length = part.shape[1]
            if length < size:
                mode = "reflect" if length > size // 2 + 1 else "constant"
                part = torch.nn.functional.pad(part[None], (0, size - length), mode=mode)[0]
            with autocast:
                y = self.model(part[None].to(self.device))[0][self.piano].float().cpu()
            w = window.clone()
            if i == 0:
                w[:fade] = 1
            if i + size >= total:
                w[-fade:] = 1
            out[:, i:i + length] += y[:, :length] * w[:length]
            count[i:i + length] += w[:length]
        piano = (out / count.clamp_min(1e-8)).numpy()
        if padded:
            piano = piano[:, border:-border]
        out_path.parent.mkdir(parents=True, exist_ok=True)
        sf.write(out_path, np.nan_to_num(piano).T, SR, subtype="PCM_16")
        return out_path


class DemucsSeparator:
    name = "htdemucs_6s"

    def __init__(self, device: str = "cuda") -> None:
        from demucs.pretrained import get_model

        torch.hub.set_dir(str(WEIGHTS / "demucs"))
        self.model = get_model("htdemucs_6s").to(device).eval()
        self.device = device

    @torch.no_grad()
    def separate(self, mix: np.ndarray, sr: int, out_path: Path) -> Path:
        from demucs.apply import apply_model

        x = torch.from_numpy(_stereo_44k(mix, sr).T.copy())
        ref = x.mean(0)
        x = (x - ref.mean()) / (ref.std() + 1e-8)
        out = apply_model(self.model, x[None], device=self.device, split=True, overlap=0.25,
                          progress=False)[0]
        out = out * (ref.std() + 1e-8) + ref.mean()
        piano = out[self.model.sources.index("piano")].cpu().numpy()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        sf.write(out_path, piano.T, SR, subtype="PCM_16")
        return out_path


SEPARATORS = {"bs_roformer": BSRoformerSeparator, "htdemucs_6s": DemucsSeparator}


def get_separator(name: str, device: str) -> Separator:
    if name not in SEPARATORS:
        raise KeyError(f"unknown separator '{name}', known: {', '.join(SEPARATORS)}")
    return SEPARATORS[name](device)
