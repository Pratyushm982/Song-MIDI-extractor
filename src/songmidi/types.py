"""Shared constants and simple types used across the package."""

from __future__ import annotations

SAMPLE_RATE = 16_000
HOP_LENGTH = 256  # same front end as hFT-Transformer: 16 kHz, hop 256
FPS = SAMPLE_RATE / HOP_LENGTH  # 62.5 frames per second
MIN_PITCH = 21  # A0, lowest piano key
N_KEYS = 88

# A note list is a float array of shape [N, 4] with these columns (times in seconds).
NOTE_COLUMNS = ("onset", "offset", "pitch", "velocity")
