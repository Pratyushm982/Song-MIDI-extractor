from typer.testing import CliRunner

from songmidi import __version__
from songmidi.cli import app, environment_report


def test_version_command():
    result = CliRunner().invoke(app, ["version"])
    assert result.exit_code == 0
    assert result.output.strip() == __version__


def test_environment_report_has_core_keys():
    report = environment_report()
    for key in ("python", "torch", "cuda", "ffmpeg"):
        assert key in report
    assert report["python"].startswith("3.11")


def test_doctor_runs():
    result = CliRunner().invoke(app, ["doctor"])
    assert result.exit_code == 0
    assert "cuda:" in result.output
