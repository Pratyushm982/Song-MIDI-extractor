"""Phase 14: the report and the README table come from the same CSVs."""

import shutil
from pathlib import Path

import pytest

from songmidi.eval.report import END, START, build, summary_table

CSVS = ("own_model.csv", "finetune.csv", "hands.csv", "timing.csv", "songs.csv")


def test_report_and_readme_are_rebuilt_from_the_csvs(tmp_path: Path) -> None:
    results = tmp_path / "results"
    results.mkdir()
    for name in CSVS:
        shutil.copy(Path("results") / name, results)
    readme = tmp_path / "README.md"
    readme.write_bytes(f"top\n{START}\nold\n{END}\nbottom\n".encode())
    text = build(results, readme).read_text(encoding="utf-8")
    new = readme.read_text(encoding="utf-8")
    assert summary_table(results) in new and "old" not in new
    assert new.startswith("top\n") and new.endswith("\nbottom\n")
    for name in ("note_f1", "finetuning", "hands"):
        assert (results / "figures" / f"{name}.png").stat().st_size > 10_000
        assert f"figures/{name}.png" in text
    build(results, readme)
    assert readme.read_text(encoding="utf-8") == new  # running it again changes nothing


def test_readme_without_markers_is_left_alone(tmp_path: Path) -> None:
    results = tmp_path / "results"
    results.mkdir()
    for name in CSVS:
        shutil.copy(Path("results") / name, results)
    readme = tmp_path / "README.md"
    readme.write_text("no markers", encoding="utf-8")
    with pytest.raises(ValueError):
        build(results, readme)
    assert readme.read_text(encoding="utf-8") == "no markers"
