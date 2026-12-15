"""Plot one MAESTRO segment: log-mel input above its frame/onset label roll.

uv run python scripts/plot_maestro_example.py [manifest] [split]
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from songmidi.audio.features import LogMel  # noqa: E402
from songmidi.data.dataset import SegmentDataset  # noqa: E402
from songmidi.types import FPS, MIN_PITCH  # noqa: E402

manifest = sys.argv[1] if len(sys.argv) > 1 else "data/processed/maestro/manifest.csv"
split = sys.argv[2] if len(sys.argv) > 2 else "test"
out = Path("results/figures/maestro_example.png")

ds = SegmentDataset(manifest, split, segment_seconds=8.192, random=False)
item = ds[min(3, len(ds) - 1)]  # a segment from inside the first piece
mel = LogMel()(item["audio"][None])[0]
seconds = ds.n_frames / FPS

fig, (a, b) = plt.subplots(2, 1, figsize=(12, 7), sharex=True)
a.imshow(mel.T.numpy(), origin="lower", aspect="auto", extent=(0, seconds, 0, mel.shape[1]))
a.set(title=f"Log-mel input ({ds.pieces[0]['id'][:60]})", ylabel="mel bin")
b.imshow(item["frame"].T.numpy(), origin="lower", aspect="auto", cmap="Greys",
         extent=(0, seconds, MIN_PITCH, MIN_PITCH + 88))
on_t, on_k = item["onset"].nonzero(as_tuple=True)
b.scatter(on_t / FPS, on_k + MIN_PITCH + 0.5, s=8, c="tab:red", label="onset")
b.set(title="Label roll (frames, onsets)", xlabel="seconds", ylabel="MIDI pitch")
b.legend(loc="upper right")
fig.tight_layout()
out.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(out, dpi=110)
print(f"saved {out}")
