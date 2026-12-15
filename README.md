# Song MIDI

Turn a song into a playable piano MIDI file with neural-network transcription, then learn it in a falling-notes piano player.

> Work in progress. The setup is done; the transcription engine, model training and player are built in later steps.

## Parts

- **Transcription engine (Python):** isolate the piano, predict notes with a transcription model (fine-tuned and trained by us), clean up, find beats and bars, split the hands, export MIDI.
- **Learning player (web):** falling notes, real piano sound, speed 0.25x–1x, A–B loop, left/right hand on/off, wait mode.

## Setup (Windows, PowerShell)

Needs [uv](https://docs.astral.sh/uv/), Node.js LTS and ffmpeg.

```powershell
uv sync
uv run songmidi doctor
npm --prefix player install
```

## Checks

```powershell
uv run pytest -q
uv run ruff check .
npm --prefix player test
npm --prefix player run build
```
