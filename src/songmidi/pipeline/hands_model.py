"""Hand split for the pipeline: the learned GRU when its checkpoint exists, else the rules."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import numpy as np

from songmidi.pipeline.hands_rule import split_hands as split_rule

CHECKPOINT = Path("checkpoints/hands_gru/best.pt")


def get_hand_splitter(kind: str = "model", checkpoint: Path = CHECKPOINT,
                      echo: Callable[[str], None] = print
                      ) -> tuple[str, Callable[[np.ndarray], np.ndarray]]:
    """Returns (name actually used, fn(notes [N, 4] sorted) -> bool right [N])."""
    if kind == "rule":
        return "rule", split_rule
    if not checkpoint.exists():
        echo(f"hands: {checkpoint} not found, using the rules")
        return "rule", split_rule
    from songmidi.models.hands import predict_right
    from songmidi.train.hands import load_hands_net

    net = load_hands_net(checkpoint, "cpu")  # tiny model: CPU keeps the GPU free
    return "model", lambda notes: predict_right(net, notes)
