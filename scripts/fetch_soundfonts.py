"""Download FluidSynth (official Windows build) and the FreePats piano SoundFonts (D26).

uv run python scripts/fetch_soundfonts.py
Archives go to data/raw/soundfonts/, extracted .sf2 files to data/soundfonts/<name>.sf2,
FluidSynth to tools/fluidsynth/. Re-running skips what is already there.
"""

import shutil
import subprocess
import sys
import tempfile
import urllib.request
from pathlib import Path

FP = "https://freepats.zenvoid.org/Piano"
GH = "https://github.com/freepats"
FLUIDSYNTH = ("https://github.com/FluidSynth/fluidsynth/releases/download/v2.6.4/"
              "fluidsynth-v2.6.4-win10-x64-cpp11.zip")
# name -> (url, licence, role)
SOUNDFONTS = {
    "upright_kw": (f"{FP}/UprightPianoKW/UprightPianoKW-SF2-20220221.7z", "CC0 1.0", "train"),
    "ydp_grand": (f"{FP}/YDP-GrandPiano/YDP-GrandPiano-SF2-20160804.tar.bz2", "CC BY 3.0",
                  "train"),
    "fm_piano1": (f"{GH}/fm-piano1/releases/download/2019-09-16/FM-Piano1-SF2-20190916.7z",
                  "CC0 1.0", "train"),
    "fm_piano2": (f"{GH}/fm-piano2/releases/download/2016-11-12/FM-Piano2-SF2-20161112.7z",
                  "CC0 1.0", "train"),
    "salamander": (f"{FP}/SalamanderGrandPiano/SalamanderGrandPiano-SF2-V3+20200602.tar.xz",
                   "CC BY 3.0", "test"),
    "old_piano_fb": (f"{GH}/old-piano-FB/releases/download/2020-04-01/PianoFB-SF2-20200401.7z",
                     "CC0 1.0", "test"),
}
RAW, SF_DIR, TOOLS = Path("data/raw/soundfonts"), Path("data/soundfonts"), Path("tools")


def download(url: str, dest: Path) -> Path:
    if not dest.exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        print(f"downloading {url}", flush=True)
        tmp = dest.with_suffix(dest.suffix + ".part")
        with urllib.request.urlopen(url) as r, tmp.open("wb") as f:
            shutil.copyfileobj(r, f)
        tmp.replace(dest)
    return dest


def extract(archive: Path, into: Path) -> None:
    into.mkdir(parents=True, exist_ok=True)
    # Windows 11 tar (bsdtar) reads .7z, .tar.xz, .tar.bz2 and .zip
    subprocess.run(["tar", "-xf", str(archive.resolve()), "-C", str(into)], check=True)


def main() -> None:
    fs_exe = TOOLS / "fluidsynth/fluidsynth-v2.6.4-win10-x64-cpp11/bin/fluidsynth.exe"
    if not fs_exe.exists():
        extract(download(FLUIDSYNTH, RAW / "fluidsynth.zip"), TOOLS / "fluidsynth")
    print(f"fluidsynth: {fs_exe} ({'ok' if fs_exe.exists() else 'MISSING'})")
    for name, (url, licence, role) in SOUNDFONTS.items():
        out = SF_DIR / f"{name}.sf2"
        if not out.exists():
            archive = download(url, RAW / url.rsplit("/", 1)[1])
            with tempfile.TemporaryDirectory(dir=RAW) as tmp:
                extract(archive, Path(tmp))
                sf2s = sorted(Path(tmp).rglob("*.sf2"), key=lambda p: p.stat().st_size)
                if not sf2s:
                    sys.exit(f"no .sf2 inside {archive}")
                SF_DIR.mkdir(parents=True, exist_ok=True)
                shutil.move(str(sf2s[-1]), out)
        print(f"{name:13s} {role:5s} {licence:10s} {out.stat().st_size / 1e6:7.1f} MB")


if __name__ == "__main__":
    main()
