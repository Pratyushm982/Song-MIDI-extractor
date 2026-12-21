"""Download the Salamander Grand Piano samples (CC BY 3.0, Alexander Holm) for the player.

uv run python scripts/fetch_samples.py
30 MP3s (A0, then C, D#, F#, A in octaves 1-7, then C8) go to player/public/samples/,
which is git-ignored. Re-running skips files already there.
"""

import urllib.request
from pathlib import Path

BASE = "https://tonejs.github.io/audio/salamander/"  # the Tone.js project's hosted copy
OUT = Path("player/public/samples")
NAMES = ["A0"] + [f"{n}{o}" for o in range(1, 8) for n in ("C", "Ds", "Fs", "A")] + ["C8"]


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for name in NAMES:
        dest = OUT / f"{name}.mp3"
        if dest.exists() and dest.stat().st_size > 0:
            continue
        tmp = dest.with_suffix(".part")
        with urllib.request.urlopen(BASE + dest.name, timeout=60) as r:
            tmp.write_bytes(r.read())
        tmp.replace(dest)
        print(f"{dest.name}  {dest.stat().st_size // 1024} KB", flush=True)
    total = sum(f.stat().st_size for f in OUT.glob("*.mp3"))
    print(f"{len(NAMES)} samples in {OUT} ({total / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
