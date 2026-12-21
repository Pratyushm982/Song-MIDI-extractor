"""Score registered models on a manifest split; write per-piece and summary CSVs."""

from __future__ import annotations

import csv
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np

from songmidi.audio.io import load_audio
from songmidi.data.dataset import pick_subset, read_manifest
from songmidi.data.labels import midi_to_notes
from songmidi.eval.metrics import score
from songmidi.models.registry import get_model
from songmidi.pipeline.postprocess import decode_notes
from songmidi.types import SAMPLE_RATE

METRICS = ["note_p", "note_r", "note_f1", "note_offset_f1", "note_offset_velocity_f1", "frame_f1"]


def run(cfg: dict, subset: int | None = None, testset: str = "maestro",
        models: list[str] | None = None, echo: Callable[[str], None] = print) -> Path:
    """testset: a key of cfg["testsets"] (manifest paths); models overrides cfg["models"]."""
    models = models or cfg["models"]
    pieces = pick_subset(read_manifest(cfg["testsets"][testset], cfg["split"]), subset)
    prefix = "baselines" if testset == "maestro" else testset
    tag = f"subset{len(pieces)}" if subset else "full"
    out_dir = Path(cfg.get("out_dir", "results"))
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for name in models:
        model = get_model(name)
        echo(f"== {name}: {len(pieces)} pieces ({testset} {cfg['split']}) ==")
        for k, p in enumerate(pieces, 1):
            audio = load_audio(p["audio"])
            t0 = time.perf_counter()
            est = decode_notes(model.transcribe(audio, SAMPLE_RATE))
            secs = time.perf_counter() - t0
            s = score(midi_to_notes(p["midi"]), est)
            rows.append({"model": name, "id": p["id"], "seconds": round(secs, 2), **s})
            echo(f"[{k}/{len(pieces)}] note F1 {s['note_f1']:.3f}  "
                 f"+offset {s['note_offset_f1']:.3f}  ({secs:.1f} s)  {p['id'][:50]}")
        del model
    per_piece = out_dir / f"{prefix}_{tag}_pieces.csv"
    with per_piece.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    summary = out_dir / f"{prefix}_{'subset' if subset else 'full'}.csv"
    with summary.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["model", "pieces", *METRICS])
        for name in models:
            mine = [r for r in rows if r["model"] == name]
            means = (f"{np.mean([r[m] for r in mine]):.4f}" for m in METRICS)
            w.writerow([name, len(mine), *means])
    echo(summary.read_text(encoding="utf-8"))
    echo(f"per piece: {per_piece}")
    return summary
