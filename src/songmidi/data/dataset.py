"""PyTorch Dataset of fixed-length audio segments with their label rolls."""

from __future__ import annotations

import csv
from collections.abc import Callable
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from torch.utils.data import Dataset

from songmidi.data.labels import midi_to_notes, notes_to_rolls
from songmidi.types import HOP_LENGTH, SAMPLE_RATE


def read_manifest(path: str | Path, split: str | None = None) -> list[dict[str, str]]:
    """Rows of manifest.csv (split, id, audio, midi, duration); paths are relative to its folder."""
    path = Path(path)
    with path.open(newline="", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if split is None or r["split"] == split]
    for r in rows:
        r["audio"] = str(path.parent / r["audio"])
        r["midi"] = str(path.parent / r["midi"])
    return rows


def pick_subset(pieces: list[dict], n: int | None) -> list[dict]:
    """n pieces spread evenly over the (year-sorted) split, so a subset covers all years."""
    pieces = sorted(pieces, key=lambda p: p["id"])
    if not n or n >= len(pieces):
        return pieces
    return [pieces[i] for i in np.linspace(0, len(pieces) - 1, n).round().astype(int)]


class SegmentDataset(Dataset):
    """Each item: audio float32 [samples] plus onset/frame/offset/velocity [frames, 88].

    random=True (training): one random segment per piece per item, __len__ = pieces.
    random=False (validation): the pieces tiled into consecutive segments, fixed order.
    augment=True: random room/EQ/noise/codec chain per item (training on robust data).
    label_fn: notes -> labels for the segment (default: hard rolls; hFT uses soft labels).
    """

    def __init__(self, manifest: str | Path, split: str, segment_seconds: float = 10.0,
                 random: bool = True, augment: bool = False,
                 label_fn: Callable[..., dict[str, np.ndarray]] = notes_to_rolls) -> None:
        self.n_samples = int(segment_seconds * SAMPLE_RATE)
        assert self.n_samples % HOP_LENGTH == 0, "segment length must be a whole number of frames"
        self.n_frames = self.n_samples // HOP_LENGTH
        self.pieces = read_manifest(manifest, split)
        if not self.pieces:
            raise ValueError(f"no pieces for split '{split}' in {manifest}")
        self.random = random
        self.augment = augment  # random real-world conditions per item (Phase 5)
        self.label_fn = label_fn  # (notes, n_frames, start_seconds) -> label arrays
        self._notes: dict[int, np.ndarray] = {}  # small: a few thousand notes per piece
        self._lengths = [sf.info(p["audio"]).frames for p in self.pieces]
        self.index = [] if random else [
            (i, s) for i, n in enumerate(self._lengths)
            for s in range(0, max(n - self.n_samples, 0) + 1, self.n_samples)
        ]

    def __len__(self) -> int:
        return len(self.pieces) if self.random else len(self.index)

    def _piece_notes(self, i: int) -> np.ndarray:
        if i not in self._notes:
            self._notes[i] = midi_to_notes(self.pieces[i]["midi"])
        return self._notes[i]

    def __getitem__(self, item: int) -> dict[str, torch.Tensor]:
        if self.random:
            i = item
            span = max(self._lengths[i] - self.n_samples, 0) // HOP_LENGTH
            # torch RNG, not numpy: DataLoader seeds torch differently in each worker
            start = int(torch.randint(0, span + 1, ())) * HOP_LENGTH  # frame-aligned
        else:
            i, start = self.index[item]
        audio, _ = sf.read(self.pieces[i]["audio"], start=start, stop=start + self.n_samples,
                           dtype="float32", always_2d=False)
        audio = np.pad(audio, (0, self.n_samples - len(audio)))  # short pieces / last segment
        if self.augment:
            from songmidi.data.augment import random_augment

            audio = random_augment(audio, np.random.default_rng(int(torch.randint(0, 2**31, ()))))
        rolls = self.label_fn(self._piece_notes(i), self.n_frames, start / SAMPLE_RATE)
        out = {k: torch.from_numpy(v) for k, v in rolls.items()}
        out["audio"] = torch.from_numpy(audio)
        return out
