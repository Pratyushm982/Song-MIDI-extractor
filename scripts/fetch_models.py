"""Download the trained models (CC BY-NC-SA 4.0, non-commercial) into checkpoints/.

uv run python scripts/fetch_models.py
uv run python scripts/fetch_models.py songmidi-models.zip    # already downloaded by hand
Files that are already in checkpoints/ are kept.
"""

import hashlib
import sys
import tempfile
import urllib.request
import zipfile
from pathlib import Path

URL = ("https://github.com/Pratyushm982/Song-MIDI-extractor/releases/download/"
       "models-v1/songmidi-models.zip")
SHA256 = "188cdd208a1e8bb3877f4757f4e2751ca484a2dbfb3abf4c65033bcaaac88727"


def install(archive: Path, root: Path, sha256: str = SHA256) -> list[str]:
    """Check the archive, then unpack the files root does not have yet. Returns their names."""
    with archive.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != sha256:
            sys.exit(f"{archive.name} is incomplete or not the expected file: download it again")
    with zipfile.ZipFile(archive) as z:
        new = [n for n in z.namelist() if not (root / n).exists()]
        z.extractall(root, new)
    return new


def main() -> None:
    if len(sys.argv) > 1:
        new = install(Path(sys.argv[1]), Path("."))
    else:
        with tempfile.TemporaryDirectory() as tmp:
            archive = Path(tmp) / "songmidi-models.zip"
            print("downloading 140 MB ...", flush=True)
            urllib.request.urlretrieve(URL, archive)
            new = install(archive, Path("."))
    print("\n".join(new) or "nothing to do: every model is already here")


if __name__ == "__main__":
    main()
