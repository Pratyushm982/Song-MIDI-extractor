"""The `songmidi` command line. Subcommands are added phase by phase."""

from __future__ import annotations

import platform
import shutil
import sys
from pathlib import Path

import typer

from songmidi import __version__, resources

# light mode (D24): thread caps must be set before numpy/torch load, so do it at import
resources.limit_threads_env()
resources.lower_priority()

# Windows consoles/pipes may be cp1252: third-party progress prints (emoji) must not crash runs
for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(errors="replace")

app = typer.Typer(
    help="Song MIDI: audio to piano MIDI, and the tools around it.",
    no_args_is_help=True,
)


@app.callback()
def _light_mode() -> None:
    """Runs before every command: cap torch CPU threads and GPU memory."""
    resources.limit_torch()


def environment_report() -> dict[str, str]:
    """Collect facts about the Python, torch, GPU and ffmpeg setup."""
    report: dict[str, str] = {
        "songmidi": __version__,
        "python": sys.version.split()[0],
        "platform": platform.platform(),
    }
    try:
        import torch

        report["torch"] = torch.__version__
        report["torch_cuda_build"] = str(torch.version.cuda)
        cuda = torch.cuda.is_available()
        report["cuda"] = str(cuda)
        if cuda:
            report["gpu"] = torch.cuda.get_device_name(0)
            free, total = torch.cuda.mem_get_info(0)
            report["vram_free_gb"] = f"{free / 1024**3:.2f}"
            report["vram_total_gb"] = f"{total / 1024**3:.2f}"
    except ImportError:
        report["torch"] = "not installed"
        report["cuda"] = "False"
    try:
        import torchaudio

        report["torchaudio"] = torchaudio.__version__
    except ImportError:
        report["torchaudio"] = "not installed"
    report["ffmpeg"] = shutil.which("ffmpeg") or "not found"
    return report


@app.command()
def doctor() -> None:
    """Print the environment: Python, torch, CUDA, GPU, free VRAM, ffmpeg."""
    for key, value in environment_report().items():
        typer.echo(f"{key}: {value}")


@app.command()
def version() -> None:
    """Print the songmidi version."""
    typer.echo(__version__)


data_app = typer.Typer(help="Fetch and prepare datasets.", no_args_is_help=True)
app.add_typer(data_app, name="data")


@data_app.command("maestro")
def data_maestro(
    config: Path = typer.Option(Path("configs/data/maestro.yaml"), help="Data config YAML."),
    limit: int | None = typer.Option(None, help="Fetch at most this many pieces this run."),
) -> None:
    """Fetch the configured MAESTRO subset as 16 kHz FLAC and write the manifest."""
    import yaml

    from songmidi.data.maestro import fetch

    fetch(yaml.safe_load(config.read_text(encoding="utf-8")), limit=limit, echo=typer.echo)


@app.command()
def transcribe(
    song: Path = typer.Argument(..., exists=True, dir_okay=False, help="Audio file."),
    model: str = typer.Option("hft_finetuned", help="Transcription model."),
    separator: str = typer.Option("bs_roformer", help="bs_roformer | htdemucs_6s"),
    no_separate: bool = typer.Option(False, "--no-separate", help="Solo piano: skip separation."),
    hands: str = typer.Option("model", help="model (learned, Phase 11) | rule"),
) -> None:
    """Song -> two-hand MIDI in data/library/<song>/."""
    from songmidi.pipeline.run import transcribe_song

    transcribe_song(song, model=model, separator=None if no_separate else separator,
                    echo=typer.echo, hands=hands)


@app.command()
def serve(
    port: int = typer.Option(8000, help="Port on this computer."),
    open_browser: bool = typer.Option(True, "--open/--no-open", help="Open the player."),
) -> None:
    """Local app: upload songs in the browser (only this computer can reach it)."""
    import threading
    import webbrowser

    import uvicorn

    from songmidi.server.app import PLAYER_DIST, create_app

    if not (PLAYER_DIST / "index.html").exists():
        typer.echo("player not built yet: run  npm --prefix player run build  (API still starts)")
    url = f"http://127.0.0.1:{port}"
    if open_browser:
        threading.Timer(1.5, webbrowser.open, [url]).start()
    typer.echo(f"Song MIDI at {url}  (Ctrl+C to stop)")
    uvicorn.run(create_app(), host="127.0.0.1", port=port, log_level="warning")


@data_app.command("robust")
def data_robust(
    config: Path = typer.Option(Path("configs/data/robust_piano.yaml"), help="Data config."),
) -> None:
    """Render MAESTRO MIDI with other pianos (+ room/noise/codec) into the robust dataset."""
    import yaml

    from songmidi.data.render import build_robust

    build_robust(yaml.safe_load(config.read_text(encoding="utf-8")), echo=typer.echo)


@data_app.command("hands")
def data_hands(
    config: Path = typer.Option(Path("configs/train/hands_gru.yaml"), help="Hands config."),
    limit: int | None = typer.Option(None, help="Only the first N performances (quick test)."),
) -> None:
    """ASAP scores + performances -> per-note left/right labels (Phase 11)."""
    import yaml

    from songmidi.data.hands_data import build_hands

    build_hands(yaml.safe_load(config.read_text(encoding="utf-8"))["data"], limit=limit,
                echo=typer.echo)


@app.command("eval-hands")
def eval_hands(
    config: Path = typer.Option(Path("configs/train/hands_gru.yaml"), help="Hands config."),
    split: str = typer.Option("test", help="valid | test"),
) -> None:
    """Hand accuracy: middle-C split vs rules vs learned model -> results/hands.csv."""
    import yaml

    from songmidi.train.hands import evaluate, load_hands_net, write_results

    cfg = yaml.safe_load(config.read_text(encoding="utf-8"))
    ck = Path(cfg["out"]) / "best.pt"
    net = load_hands_net(ck) if ck.exists() else None
    write_results(evaluate(cfg, net, split, echo=typer.echo), Path(cfg["results"]))


@app.command("eval")
def eval_cmd(
    config: Path = typer.Option(Path("configs/eval/benchmark.yaml"), help="Benchmark config."),
    subset: int | None = typer.Option(None, help="Score only N pieces spread over the split."),
    testset: str = typer.Option("maestro", help="maestro | robust | maestro,robust"),
    models: str | None = typer.Option(None, help="Comma-separated, e.g. hft_pretrained"),
) -> None:
    """Score the configured models with mir_eval and write results CSVs."""
    import yaml

    from songmidi.eval.benchmark import run

    cfg = yaml.safe_load(config.read_text(encoding="utf-8"))
    for name in testset.split(","):
        run(cfg, subset=subset, testset=name, models=models.split(",") if models else None,
            echo=typer.echo)


@app.command()
def report() -> None:
    """Rebuild results/report.md, its figures and the README table from the results CSVs."""
    from songmidi.eval.report import build

    typer.echo(f"wrote {build()}")


@app.command("train")
def train_cmd(
    config: Path = typer.Option(Path("configs/train/hft_finetune.yaml"), help="Train config."),
    overfit_test: bool = typer.Option(False, help="Quick bug check: memorise 10 segments."),
    allow_laptop: bool = typer.Option(False, help="Allow real training on the laptop (D24)."),
    resume: bool = typer.Option(False, help="Continue from <stage>/last.pt."),
    max_hours: float | None = typer.Option(None, help="Stop after this many hours (own_crnn)."),
) -> None:
    """Train from a config: hFT fine-tune (6), hand model (11), own CRNN (12-13). On Kaggle."""
    import yaml

    cfg = yaml.safe_load(config.read_text(encoding="utf-8"))
    extra = {}
    if cfg.get("task") == "hands":  # Phase 11 hand model
        from songmidi.train.hands import run
    elif cfg.get("task") == "crnn":  # Phase 12-13 own model
        from songmidi.train.crnn import run

        extra["max_hours"] = max_hours
    else:
        from songmidi.train.hft import run

    res = run(cfg, overfit_test=overfit_test,
              allow_laptop=allow_laptop, resume=resume, echo=typer.echo, **extra)
    if overfit_test and not res["pass"]:
        raise typer.Exit(1)


if __name__ == "__main__":
    app()
