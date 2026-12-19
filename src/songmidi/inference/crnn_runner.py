"""Transcriber for our own CRNN (Phase 12): audio -> FramePredictions in fixed chunks."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from songmidi.audio.io import to_mono_resampled
from songmidi.inference.base import FramePredictions
from songmidi.models.crnn import ARCHS
from songmidi.types import FPS, HOP_LENGTH, SAMPLE_RATE

CHUNK_SECONDS = 20.0  # shortcut: chunks are joined without overlap; fine for a 20 s GRU context


def load_crnn(path: Path, device: str) -> tuple[torch.nn.Module, dict]:
    """The model and its tuned thresholds ({} for checkpoints saved before Phase 13)."""
    ck = torch.load(path, map_location=device, weights_only=False)
    net = ARCHS[ck.get("arch", "crnn")](**ck.get("params", {})).to(device)
    net.load_state_dict(ck["model"])
    return net.eval(), ck.get("thresholds", {})


def recentre(p: np.ndarray, thr: float) -> np.ndarray:
    """Monotonic remap that moves probability thr to 0.5 (logit(p) - logit(thr)), so the shared
    decoder's 0.5 threshold acts as the tuned one; peaks and ordering are unchanged."""
    if thr == 0.5:
        return p
    p = np.clip(p, 1e-7, 1 - 1e-7)
    odds = p / (1 - p) * (1 - thr) / thr
    return (odds / (1 + odds)).astype(np.float32)


class CRNNTranscriber:
    def __init__(self, ckpt: Path | None = None, net: torch.nn.Module | None = None,
                 device: str | None = None, name: str = "own_crnn") -> None:
        self.name = name
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.thresholds: dict = {}
        if net is None:
            net, self.thresholds = load_crnn(ckpt, self.device)
        self.net = net

    @torch.no_grad()
    def transcribe(self, audio: np.ndarray, sr: int) -> FramePredictions:
        x = to_mono_resampled(audio, sr) if sr != SAMPLE_RATE else audio.astype(np.float32)
        chunk = int(CHUNK_SECONDS * SAMPLE_RATE)
        n_frames = len(x) // HOP_LENGTH
        x = np.pad(x, (0, -len(x) % chunk))
        was_training = self.net.training
        self.net.eval()
        keys = ("onset", "offset", "frame", "velocity")
        outs: dict[str, list[np.ndarray]] = {k: [] for k in keys}
        for a in range(0, len(x), chunk):
            seg = torch.from_numpy(x[a:a + chunk])[None].to(self.device)
            with torch.autocast(self.device.split(":")[0], dtype=torch.float16,
                                enabled=self.device.startswith("cuda")):
                o = self.net(seg)
            for k in ("onset", "offset", "frame"):
                outs[k].append(torch.sigmoid(o[k].float())[0].cpu().numpy())
            outs["velocity"].append(o["velocity"].float()[0].cpu().numpy() * 127)
        self.net.train(was_training)
        cat = {k: np.concatenate(v)[:n_frames] for k, v in outs.items()}
        for k in ("onset", "offset", "frame"):
            cat[k] = recentre(cat[k], self.thresholds.get(k, 0.5))
        return FramePredictions(cat["onset"], cat["frame"], cat["offset"], cat["velocity"], FPS)
