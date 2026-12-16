"""Stored songs: data/library/<song-id>/ = uploaded audio, piano stem and <model>.mid."""

from __future__ import annotations

import shutil
from pathlib import Path

from songmidi.pipeline.run import LIBRARY, song_id

AUDIO_EXT = {".mp3", ".wav", ".flac", ".m4a", ".ogg", ".aac"}


def song_dir(sid: str, root: Path = LIBRARY) -> Path | None:
    """The folder for an id, or None if the id is unknown or tries to leave the library."""
    d = (root / sid).resolve()
    if d.parent != root.resolve() or not d.is_dir():
        return None
    return d


def save_upload(filename: str, data: bytes, root: Path = LIBRARY) -> tuple[str, Path]:
    name = Path(filename).name  # drop any folder parts the browser sent
    if Path(name).suffix.lower() not in AUDIO_EXT:
        raise ValueError(f"not an audio file: {name}")
    path = Path(name)
    sid = song_id(path)
    d = root / sid
    d.mkdir(parents=True, exist_ok=True)
    out = d / name
    out.write_bytes(data)
    return sid, out


def audio_file(d: Path) -> Path | None:
    """The original upload (not the separated piano stem)."""
    for f in sorted(d.iterdir()):
        if f.suffix.lower() in AUDIO_EXT and not f.name.startswith("piano_"):
            return f
    return None


def midi_files(d: Path) -> list[Path]:
    return sorted(d.glob("*.mid"))


def entry(d: Path) -> dict:
    audio = audio_file(d)
    mids = midi_files(d)
    return {
        "id": d.name,
        "name": audio.stem if audio else d.name,
        "models": [m.stem for m in mids],
        "has_audio": audio is not None,
        "updated": max((f.stat().st_mtime for f in d.iterdir()), default=0.0),
    }


def list_songs(root: Path = LIBRARY) -> list[dict]:
    if not root.exists():
        return []
    songs = [entry(d) for d in root.iterdir() if d.is_dir() and midi_files(d)]
    return sorted(songs, key=lambda s: -s["updated"])


def delete_song(sid: str, root: Path = LIBRARY) -> bool:
    d = song_dir(sid, root)
    if d is None:
        return False
    shutil.rmtree(d)
    return True
