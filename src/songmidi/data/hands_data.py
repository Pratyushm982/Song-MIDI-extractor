"""Hand labels from ASAP (Phase 11): each performed note gets the staff of the score note it is
aligned to (staff 1 = treble = right hand, else left). Inserted notes (no score note) get -1
and are kept as context but not scored. Splits are by piece, so no piece is in two splits.

Output: one .npz with all performances concatenated:
  notes  float32 [N, 4]  onset, offset (s), pitch, velocity (1-127), sorted by onset then pitch
  labels int8 [N]        1 right, 0 left, -1 unknown
  starts int64 [P + 1]   performance p is notes[starts[p]:starts[p + 1]]
  split  <U5 [P], piece <U200 [P], perf <U300 [P]
"""

from __future__ import annotations

import csv
import hashlib
from collections.abc import Callable
from pathlib import Path

import numpy as np


def piece_split(composer: str, title: str, valid: float = 0.1, test: float = 0.1) -> str:
    """Stable split from the piece name, so every performance of a piece lands together."""
    h = int(hashlib.md5(f"{composer}/{title}".encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
    return "test" if h < test else "valid" if h < test + valid else "train"


def staff_by_id(xml: Path) -> dict[str, int]:
    import partitura as pt

    na = pt.utils.music.ensure_notearray(pt.load_musicxml(str(xml)), include_staff=True)
    return {str(i): int(s) for i, s in zip(na["id"], na["staff"], strict=True)}


def performance_labels(perf_mid: Path, alignment: Path,
                       staffs: dict[str, int]) -> tuple[np.ndarray, np.ndarray]:
    import partitura as pt

    pa = pt.load_performance_midi(str(perf_mid)).note_array()
    xml_of: dict[str, str] = {}
    with alignment.open(encoding="utf-8") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            if row["xml_id"] not in ("insertion", "") and row["midi_id"] not in ("deletion", ""):
                xml_of[row["midi_id"]] = row["xml_id"].rsplit("-", 1)[0]  # drop "-<repeat>"
    notes = np.stack([pa["onset_sec"], pa["onset_sec"] + pa["duration_sec"], pa["pitch"],
                      pa["velocity"]], axis=1).astype(np.float32)
    labels = np.full(len(pa), -1, dtype=np.int8)
    for i, mid in enumerate(pa["id"]):
        staff = staffs.get(xml_of.get(str(mid), ""))
        if staff is not None:
            labels[i] = 1 if staff == 1 else 0
    order = np.lexsort((notes[:, 2], notes[:, 0]))
    return notes[order], labels[order]


def build_hands(cfg: dict, limit: int | None = None,
                echo: Callable[[str], None] = print) -> Path:
    root = Path(cfg["asap_root"])
    out = Path(cfg["out"])
    rows = list(csv.DictReader((root / "metadata.csv").open(encoding="utf-8")))
    rows = [r for r in rows if r["robust_note_alignment"] in ("1", "1.0")]
    if limit:
        rows = rows[:limit]
    all_notes, all_labels, starts, split, piece, perf = [], [], [0], [], [], []
    staffs_cache: dict[str, dict[str, int]] = {}
    for k, r in enumerate(rows):
        try:
            if r["xml_score"] not in staffs_cache:
                staffs_cache = {r["xml_score"]: staff_by_id(root / r["xml_score"])}  # one score at a time
            notes, labels = performance_labels(root / r["midi_performance"],
                                               root / r["note_alignments"],
                                               staffs_cache[r["xml_score"]])
        except Exception as e:  # a few ASAP files do not parse; skip them, say which
            echo(f"skip {r['midi_performance']}: {type(e).__name__}: {e}")
            continue
        all_notes.append(notes)
        all_labels.append(labels)
        starts.append(starts[-1] + len(notes))
        split.append(piece_split(r["composer"], r["title"]))
        piece.append(f"{r['composer']}/{r['title']}")
        perf.append(r["midi_performance"])
        if (k + 1) % 50 == 0:
            echo(f"{k + 1}/{len(rows)} performances")
    out.parent.mkdir(parents=True, exist_ok=True)
    labels = np.concatenate(all_labels)
    np.savez_compressed(out, notes=np.concatenate(all_notes), labels=labels,
                        starts=np.array(starts), split=np.array(split), piece=np.array(piece),
                        perf=np.array(perf))
    sp = np.array(split)
    echo(f"{len(perf)} performances, {len(labels)} notes ({(labels >= 0).mean():.1%} labelled, "
         f"{(labels == 1).sum() / max(1, (labels >= 0).sum()):.1%} right) -> {out}")
    echo("pieces per split: " + ", ".join(
        f"{s} {len(set(np.array(piece)[sp == s]))}" for s in ("train", "valid", "test")))
    return out


def load_hands(path: Path) -> dict:
    d = np.load(path)
    return {k: d[k] for k in d.files}


def performances(data: dict, split: str) -> list[tuple[np.ndarray, np.ndarray]]:
    s = data["starts"]
    return [(data["notes"][s[i]:s[i + 1]], data["labels"][s[i]:s[i + 1]])
            for i in range(len(data["split"])) if data["split"][i] == split]
