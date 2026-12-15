"""The Transcriber protocol: the only way the benchmark and pipeline talk to a model."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np


@dataclass
class FramePredictions:
    """Per-frame model output over 88 keys. onset/frame/offset are probabilities in [0, 1];
    velocity is 0-127. `notes` ([N, 4] onset, offset, pitch, velocity) is set only by models
    that decode their own notes (Basic Pitch); otherwise pipeline.postprocess decodes."""

    onset: np.ndarray
    frame: np.ndarray
    offset: np.ndarray
    velocity: np.ndarray
    fps: float
    notes: np.ndarray | None = None


class Transcriber(Protocol):
    name: str

    def transcribe(self, audio: np.ndarray, sr: int) -> FramePredictions:
        """audio: mono float32 at `sr`."""
        ...
