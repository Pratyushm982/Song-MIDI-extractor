"""FastAPI app: upload a song, follow its job, download MIDI and audio, serve the player."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Annotated

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from songmidi.pipeline.run import LIBRARY, MODELS, transcribe_song
from songmidi.server import library
from songmidi.server.jobs import JobRunner, RunFn

DEFAULT_MODEL = "hft_finetuned"
MAX_UPLOAD = 200 * 1024 * 1024  # a 10-minute WAV is ~100 MB
PLAYER_DIST = Path("player/dist")


def _pipeline(root: Path) -> RunFn:
    def run(path: Path, model: str, stage: Callable[[str], None]) -> Path:
        return transcribe_song(path, model=model, library=root, stage=stage)
    return run


def create_app(root: Path = LIBRARY, run: RunFn | None = None,
               dist: Path | None = PLAYER_DIST) -> FastAPI:
    app = FastAPI(title="Song MIDI")
    jobs = JobRunner(run or _pipeline(root))

    def find(sid: str) -> Path:
        d = library.song_dir(sid, root)
        if d is None:
            raise HTTPException(404, "unknown song")
        return d

    @app.get("/api/models")
    def models() -> dict:
        return {"default": DEFAULT_MODEL, "models": sorted(MODELS)}

    @app.post("/api/songs")
    async def upload(file: Annotated[UploadFile, File()],
                     model: Annotated[str, Form()] = DEFAULT_MODEL) -> dict:
        if model not in MODELS:
            raise HTTPException(400, f"unknown model {model}")
        data = await file.read(MAX_UPLOAD + 1)
        if len(data) > MAX_UPLOAD:
            raise HTTPException(413, "file too large (200 MB max)")
        try:
            sid, path = library.save_upload(file.filename or "song.mp3", data, root)
        except ValueError as e:
            raise HTTPException(400, str(e)) from e
        return jobs.submit(sid, path, model).view()

    @app.get("/api/songs")
    def songs() -> list[dict]:
        return library.list_songs(root)

    @app.get("/api/songs/{sid}")
    def status(sid: str) -> dict:
        job = jobs.jobs.get(sid)
        d = library.song_dir(sid, root)
        info = library.entry(d) if d else {}
        if job:
            return {**info, **job.view()}
        if d and info["models"]:
            return {**info, "status": "done", "stage": "done"}
        raise HTTPException(404, "unknown song")

    @app.get("/api/songs/{sid}/midi")
    def midi(sid: str, model: str | None = None) -> FileResponse:
        d = find(sid)
        mids = {m.stem: m for m in library.midi_files(d)}
        name = model or (DEFAULT_MODEL if DEFAULT_MODEL in mids else next(iter(mids), None))
        if name not in mids:
            raise HTTPException(404, "no MIDI for this song yet")
        return FileResponse(mids[name], media_type="audio/midi", filename=f"{sid}-{name}.mid")

    @app.get("/api/songs/{sid}/audio")
    def audio(sid: str) -> FileResponse:
        f = library.audio_file(find(sid))
        if f is None:
            raise HTTPException(404, "no original audio stored for this song")
        return FileResponse(f)

    @app.delete("/api/songs/{sid}")
    def delete(sid: str) -> dict:
        if jobs.busy(sid):
            raise HTTPException(409, "song is still being transcribed")
        if not library.delete_song(sid, root):
            raise HTTPException(404, "unknown song")
        jobs.jobs.pop(sid, None)
        return {"deleted": sid}

    if dist and (dist / "index.html").exists():  # production: the built player at /
        app.mount("/", StaticFiles(directory=dist, html=True), name="player")
    return app
