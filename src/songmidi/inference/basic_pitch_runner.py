"""Spotify Basic Pitch (ONNX model, default settings) as a Transcriber: the baseline.

It decodes its own notes, so they are passed through in FramePredictions.notes.
"""

from __future__ import annotations

import os
import tempfile
import warnings

import numpy as np
import soundfile as sf

from songmidi.inference.base import FramePredictions


class BasicPitchTranscriber:
    name = "basic_pitch"

    def __init__(self) -> None:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            from basic_pitch import ICASSP_2022_MODEL_PATH
            from basic_pitch.inference import Model, predict
        self._predict = predict
        self._model = Model(ICASSP_2022_MODEL_PATH)

    def transcribe(self, audio: np.ndarray, sr: int) -> FramePredictions:
        # Basic Pitch only takes a file path
        fd, path = tempfile.mkstemp(suffix=".wav")
        os.close(fd)
        try:
            sf.write(path, audio, sr)
            out, _, events = self._predict(path, self._model)
        finally:
            os.remove(path)
        notes = np.array([(s, e, p, round(127 * a)) for s, e, p, a, _ in events],
                         dtype=np.float64).reshape(-1, 4)
        notes = notes[np.lexsort((notes[:, 2], notes[:, 0]))]
        frame = out["note"].astype(np.float32)
        zeros = np.zeros_like(frame)
        return FramePredictions(onset=out["onset"].astype(np.float32), frame=frame,
                                offset=zeros, velocity=zeros, fps=22050 / 256, notes=notes)
