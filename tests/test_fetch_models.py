import hashlib
import importlib.util
import zipfile
from pathlib import Path

import pytest

SCRIPT = Path(__file__).parents[1] / "scripts/fetch_models.py"


def test_install_checks_hash_and_keeps_existing(tmp_path):
    spec = importlib.util.spec_from_file_location("fetch_models", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    archive = tmp_path / "m.zip"
    with zipfile.ZipFile(archive, "w") as z:
        z.writestr("checkpoints/a/best.pt", "new")
        z.writestr("checkpoints/b/best.pt", "new")
    mine = tmp_path / "checkpoints/a/best.pt"
    mine.parent.mkdir(parents=True)
    mine.write_text("mine")

    with pytest.raises(SystemExit):
        mod.install(archive, tmp_path, "0" * 64)
    assert not (tmp_path / "checkpoints/b").exists()

    sha = hashlib.sha256(archive.read_bytes()).hexdigest()
    assert mod.install(archive, tmp_path, sha) == ["checkpoints/b/best.pt"]
    assert mine.read_text() == "mine"
