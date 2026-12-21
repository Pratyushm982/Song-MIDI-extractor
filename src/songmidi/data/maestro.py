"""Selective MAESTRO v3 fetch: chosen pieces only, read out of the 101 GB zip by HTTP range
requests, stored as 16 kHz mono FLAC with their MIDI and a manifest. Resumable."""

from __future__ import annotations

import csv
import io
import random
import shutil
import urllib.request
import zipfile
from collections.abc import Callable
from pathlib import Path

from songmidi.audio.io import load_audio, save_flac
from songmidi.types import SAMPLE_RATE

VERSION = "maestro-v3.0.0"


def _download(url: str, dest: Path) -> Path:
    if not dest.exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_suffix(dest.suffix + ".part")
        with urllib.request.urlopen(url) as r, tmp.open("wb") as f:
            shutil.copyfileobj(r, f)
        tmp.replace(dest)
    return dest


def select_pieces(rows: list[dict[str, str]], splits: dict[str, object],
                  seed: int) -> list[dict[str, str]]:
    """Per split: every row if "all", else a seeded random pick up to that many hours."""
    chosen = []
    for split, want in splits.items():
        pool = sorted((r for r in rows if r["split"] == split), key=lambda r: r["audio_filename"])
        if want != "all":
            random.Random(f"{seed}-{split}").shuffle(pool)
            budget, picked = float(want) * 3600, []
            for r in pool:
                if budget <= 0:
                    break
                picked.append(r)
                budget -= float(r["duration"])
            pool = picked
        chosen += pool
    return chosen


def _stem(row: dict[str, str]) -> str:
    return Path(row["audio_filename"]).stem


def fetch(cfg: dict, limit: int | None = None, echo: Callable[[str], None] = print) -> Path:
    """Fetch the configured subset; returns the manifest path."""
    raw, out = Path(cfg["raw_dir"]), Path(cfg["out_dir"])
    base = cfg["base_url"].rstrip("/")
    meta = _download(f"{base}/{VERSION}.csv", raw / f"{VERSION}.csv")
    midi_zip = _download(f"{base}/{VERSION}-midi.zip", raw / f"{VERSION}-midi.zip")

    with meta.open(newline="", encoding="utf-8") as f:
        rows = select_pieces(list(csv.DictReader(f)), cfg["splits"], cfg.get("seed", 0))

    def flac_path(r: dict[str, str]) -> Path:
        return out / "audio" / r["split"] / f"{_stem(r)}.flac"

    todo = [r for r in rows if not flac_path(r).exists()]
    echo(f"{len(rows)} pieces selected, {len(rows) - len(todo)} already done, "
         f"{len(todo)} to fetch" + ("" if limit is None else f" (this run: {min(limit, len(todo))})"))
    todo = todo if limit is None else todo[:limit]

    if todo:
        if cfg.get("local_zip"):
            audio_zip = zipfile.ZipFile(cfg["local_zip"])
        else:
            from remotezip import RemoteZip  # reads only the bytes of each requested member

            audio_zip = RemoteZip(f"{base}/{VERSION}.zip")
        with audio_zip, zipfile.ZipFile(midi_zip) as mz:
            for k, r in enumerate(todo, 1):
                name = f"{VERSION}/{r['audio_filename']}"
                echo(f"[{k}/{len(todo)}] {r['split']}: {r['audio_filename']} "
                     f"({float(r['duration']) / 60:.1f} min)")
                midi_out = out / "midi" / r["split"] / f"{_stem(r)}.midi"
                midi_out.parent.mkdir(parents=True, exist_ok=True)
                midi_out.write_bytes(mz.read(f"{VERSION}/{r['midi_filename']}"))
                save_flac(flac_path(r), load_audio(io.BytesIO(audio_zip.read(name))))

    return write_manifest(rows, out, echo, cfg.get("max_disk_gb"))


def write_manifest(rows: list[dict[str, str]], out: Path, echo: Callable[[str], None],
                   max_disk_gb: float | None = None) -> Path:
    """Manifest of the pieces whose FLAC exists; prints hours per split and disk use."""
    out.mkdir(parents=True, exist_ok=True)
    manifest = out / "manifest.csv"
    hours: dict[str, float] = {}
    disk = 0
    with manifest.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["split", "id", "audio", "midi", "duration"])
        for r in rows:
            audio = Path("audio") / r["split"] / f"{_stem(r)}.flac"
            if not (out / audio).exists():
                continue
            midi = Path("midi") / r["split"] / f"{_stem(r)}.midi"
            w.writerow([r["split"], _stem(r), audio.as_posix(), midi.as_posix(), r["duration"]])
            hours[r["split"]] = hours.get(r["split"], 0.0) + float(r["duration"]) / 3600
            disk += (out / audio).stat().st_size + (out / midi).stat().st_size
    for split, h in hours.items():
        echo(f"{split}: {h:.2f} h")
    gb = disk / 1024**3
    echo(f"disk: {gb:.2f} GB in {out} ({SAMPLE_RATE // 1000} kHz mono FLAC)")
    if max_disk_gb and gb > max_disk_gb:
        echo(f"WARNING: over the {max_disk_gb} GB limit in the config")
    echo(f"manifest: {manifest}")
    return manifest
