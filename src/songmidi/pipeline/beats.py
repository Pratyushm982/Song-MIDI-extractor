"""Beats and downbeats with beat_this (MIT, ISMIR 2024), run on the full mix."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

WEIGHTS = Path("checkpoints/beat_this")


def track_beats(mix: np.ndarray, sr: int, device: str) -> tuple[np.ndarray, np.ndarray]:
    """Returns (beats, downbeats) in seconds."""
    from beat_this.inference import Audio2Beats

    torch.hub.set_dir(str(WEIGHTS))  # keep the checkpoint inside the project, not ~/.cache
    tracker = Audio2Beats(checkpoint_path="final0", device=device, dbn=False)
    beats, downbeats = tracker(mix, sr)
    return np.asarray(beats, dtype=np.float64), np.asarray(downbeats, dtype=np.float64)
