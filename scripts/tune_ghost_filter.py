"""Grid-search the ghost-note filter (min duration x min velocity) on MAESTRO validation.

A note is dropped only if it is BOTH shorter than min_duration AND quieter than min_velocity.
uv run python scripts/tune_ghost_filter.py [n_pieces] [model]  (default hft_pretrained)
"""

import itertools
import sys

from songmidi import resources

resources.limit_threads_env()  # light mode (D24), before numpy/torch load
resources.lower_priority()

import numpy as np  # noqa: E402

from songmidi.audio.io import load_audio  # noqa: E402
from songmidi.data.dataset import pick_subset, read_manifest  # noqa: E402
from songmidi.data.labels import midi_to_notes  # noqa: E402
from songmidi.eval.metrics import score  # noqa: E402
from songmidi.models.registry import get_model  # noqa: E402
from songmidi.pipeline.postprocess import decode_notes, filter_ghost_notes  # noqa: E402
from songmidi.types import SAMPLE_RATE  # noqa: E402

n = int(sys.argv[1]) if len(sys.argv) > 1 else 10
pieces = pick_subset(read_manifest("data/processed/maestro/manifest.csv", "validation"), n)
resources.limit_torch()
model = get_model(sys.argv[2] if len(sys.argv) > 2 else "hft_pretrained")
print(f"model: {model.name}", flush=True)
cached = []
for k, p in enumerate(pieces, 1):
    est = decode_notes(model.transcribe(load_audio(p["audio"]), SAMPLE_RATE))
    cached.append((midi_to_notes(p["midi"]), est))
    print(f"[{k}/{len(pieces)}] {p['id'][:60]}", flush=True)

print("min_dur  min_vel  note_f1  note_offset_f1  removed")
for dur, vel in itertools.product([0.0, 0.03, 0.05, 0.08], [0, 10, 20, 30, 40]):
    s, removed = [], 0
    for ref, est in cached:
        kept = filter_ghost_notes(est, dur, vel)
        removed += len(est) - len(kept)
        s.append(score(ref, kept))
    print(f"{dur:7.2f}  {vel:7d}  {np.mean([x['note_f1'] for x in s]):.4f}  "
          f"{np.mean([x['note_offset_f1'] for x in s]):14.4f}  {removed:7d}")
