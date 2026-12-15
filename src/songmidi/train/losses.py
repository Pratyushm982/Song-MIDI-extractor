"""hFT-Transformer training loss (as Sony's m_training.py): BCE on onset/offset/frame and
cross-entropy on the 128 velocity classes, for both the 1st (frequency) and 2nd (time) outputs."""

from __future__ import annotations

import torch
import torch.nn.functional as F

EPS = 1e-6  # the model outputs probabilities; fp16 sigmoids can reach exactly 0 or 1


def hft_loss(out: tuple, target: dict[str, torch.Tensor], weight_a: float = 1.0,
             weight_b: float = 1.0) -> tuple[torch.Tensor, dict[str, float]]:
    """out: the model's 9 outputs; target: onset/offset/frame [B,T,88] float, velocity long.
    Computed in float32 (call outside autocast)."""
    total = torch.zeros((), device=out[0].device)
    parts: dict[str, float] = {}
    for tag, w, (on, off, fr, vel) in (("a", weight_a, out[0:4]), ("b", weight_b, out[5:9])):
        terms = {
            "onset": F.binary_cross_entropy(on.float().clamp(EPS, 1 - EPS), target["onset"]),
            "offset": F.binary_cross_entropy(off.float().clamp(EPS, 1 - EPS), target["offset"]),
            "frame": F.binary_cross_entropy(fr.float().clamp(EPS, 1 - EPS), target["frame"]),
            "velocity": F.cross_entropy(vel.float().reshape(-1, vel.shape[-1]),
                                        target["velocity"].reshape(-1)),
        }
        for k, v in terms.items():
            parts[f"{k}_{tag}"] = float(v.detach())
        total = total + w * sum(terms.values())
    return total, parts
