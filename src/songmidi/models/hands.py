"""Learned left/right hand split (Phase 11): a small bidirectional GRU over the note sequence.

Each note (sorted by onset, then pitch) is a pitch embedding plus timing and chord features;
the GRU reads the whole sequence both ways and outputs P(right hand) per note.
"""

from __future__ import annotations

import numpy as np
import torch
from torch import nn

CHORD_GAP = 0.03  # s; same as the rule baseline
N_FEATS = 8


def note_features(notes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """notes [N, 4] (onset, offset, pitch, velocity), sorted. Returns pitch index [N] (0-87)
    and float features [N, N_FEATS]."""
    n = len(notes)
    on, off, p, vel = (notes[:, i].astype(np.float64) for i in range(4))
    pitch_idx = np.clip(p - 21, 0, 87).astype(np.int64)
    if n == 0:
        return pitch_idx, np.zeros((0, N_FEATS), np.float32)
    dt_prev = np.diff(on, prepend=on[0])
    dt_next = np.diff(on, append=on[-1])
    chord = np.cumsum(np.diff(on, prepend=-1.0) > CHORD_GAP) - 1  # chord id per note
    size = np.bincount(chord)[chord]
    first = np.searchsorted(chord, chord)  # index of the chord's first note (lowest pitch)
    rank = (np.arange(n) - first) / np.maximum(size - 1, 1)
    mean = np.bincount(chord, weights=p)[chord] / size
    feats = np.stack([
        (p - 60) / 24,
        np.log1p(np.clip(dt_prev, 0, 10) * 10),
        np.log1p(np.clip(dt_next, 0, 10) * 10),
        np.log1p(np.clip(off - on, 0, 10) * 10),
        vel / 127,
        size / 8,
        rank,
        (p - mean) / 12,
    ], axis=1)
    return pitch_idx, feats.astype(np.float32)


class HandsGRU(nn.Module):
    def __init__(self, emb: int = 32, hidden: int = 128, layers: int = 2, dropout: float = 0.2):
        super().__init__()
        self.pitch = nn.Embedding(88, emb)
        self.inp = nn.Linear(emb + N_FEATS, hidden)
        self.gru = nn.GRU(hidden, hidden, num_layers=layers, batch_first=True,
                          bidirectional=True, dropout=dropout if layers > 1 else 0.0)
        self.out = nn.Sequential(nn.Dropout(dropout), nn.Linear(2 * hidden, 1))

    def forward(self, pitch: torch.Tensor, feats: torch.Tensor) -> torch.Tensor:
        """pitch [B, T] long, feats [B, T, F] -> logits [B, T] (> 0 = right hand)."""
        x = torch.relu(self.inp(torch.cat([self.pitch(pitch), feats], dim=-1)))
        h, _ = self.gru(x)
        return self.out(h).squeeze(-1)


@torch.no_grad()
def predict_right(net: HandsGRU, notes: np.ndarray, device: str = "cpu") -> np.ndarray:
    """bool [N], True = right hand, for notes sorted by onset then pitch."""
    if len(notes) == 0:
        return np.zeros(0, dtype=bool)
    pitch, feats = note_features(notes)
    net.eval()
    logits = net(torch.from_numpy(pitch)[None].to(device), torch.from_numpy(feats)[None].to(device))
    return (logits[0] > 0).cpu().numpy()
