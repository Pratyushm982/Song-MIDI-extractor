"""Server: upload -> job -> MIDI and audio downloads, library, delete.

The pipeline is faked by default so the suite stays light. SONGMIDI_E2E=1 runs the real one
(separation + hft_finetuned + beats on a 10 s clip, about 30 s on the laptop GPU).
"""

import io
import os
import time
from pathlib import Path

import numpy as np
import pretty_midi
import pytest
import soundfile as sf
from fastapi.testclient import TestClient

from songmidi.server.app import create_app

E2E = os.environ.get("SONGMIDI_E2E") == "1"


PIANO = sorted(Path("data/processed/maestro/audio/test").glob("*.flac"))


def clip_bytes(seconds: float = 10.0, sr: int = 44100) -> bytes:
    if E2E and PIANO:  # real piano, so the separator and model have something to find
        sr = sf.info(PIANO[0]).samplerate
        audio, _ = sf.read(PIANO[0], frames=int(seconds * sr), start=30 * sr)
        buf = io.BytesIO()
        sf.write(buf, audio, sr, format="WAV")
        return buf.getvalue()
    t = np.arange(int(seconds * sr)) / sr
    tone = 0.3 * np.sin(2 * np.pi * 261.63 * t) * (np.sin(2 * np.pi * 2 * t) > 0)  # C4 pulses
    buf = io.BytesIO()
    sf.write(buf, np.stack([tone, tone], axis=1), sr, format="WAV")
    return buf.getvalue()


def fake_run(root: Path):
    def run(path: Path, model: str, stage) -> Path:
        for s in ["separating", "transcribing", "beats", "hands", "export"]:
            stage(s)
        pm = pretty_midi.PrettyMIDI()
        inst = pretty_midi.Instrument(0, name="Right Hand")
        inst.notes.append(pretty_midi.Note(80, 60, 0.0, 0.5))
        pm.instruments.append(inst)
        out = path.parent / f"{model}.mid"
        pm.write(str(out))
        return out
    return run


def wait_done(client: TestClient, sid: str, timeout: float) -> dict:
    end = time.time() + timeout
    while time.time() < end:
        r = client.get(f"/api/songs/{sid}").json()
        if r["status"] in ("done", "error"):
            return r
        time.sleep(0.1)
    raise AssertionError("job did not finish")


@pytest.fixture
def client(tmp_path: Path) -> TestClient:
    run = None if E2E else fake_run(tmp_path)
    return TestClient(create_app(root=tmp_path, run=run, dist=None))


def test_upload_job_downloads(client: TestClient) -> None:
    r = client.post("/api/songs", files={"file": ("My Song.wav", clip_bytes(), "audio/wav")})
    assert r.status_code == 200, r.text
    sid = r.json()["id"]
    assert sid == "my-song"
    job = wait_done(client, sid, timeout=600 if E2E else 10)
    assert job["status"] == "done", job
    assert job["stage"] == "done" and job["step"] == job["steps"]

    midi = client.get(f"/api/songs/{sid}/midi")
    assert midi.status_code == 200
    assert pretty_midi.PrettyMIDI(io.BytesIO(midi.content)).instruments  # parses as MIDI
    audio = client.get(f"/api/songs/{sid}/audio")
    assert audio.status_code == 200 and audio.content == clip_bytes()

    songs = client.get("/api/songs").json()
    assert [s["id"] for s in songs] == [sid] and songs[0]["has_audio"]


@pytest.mark.skipif(E2E, reason="fake pipeline only")
def test_delete_and_errors(client: TestClient) -> None:
    up = client.post("/api/songs", files={"file": ("a.mp3", b"x" * 100, "audio/mpeg")})
    sid = up.json()["id"]
    wait_done(client, sid, timeout=10)
    assert client.delete(f"/api/songs/{sid}").status_code == 200
    assert client.get(f"/api/songs/{sid}").status_code == 404
    assert client.get("/api/songs").json() == []

    txt = client.post("/api/songs", files={"file": ("notes.txt", b"hi", "text/plain")})
    assert txt.status_code == 400
    bad = client.post("/api/songs", files={"file": ("a.mp3", b"x", "audio/mpeg")},
                      data={"model": "nope"})
    assert bad.status_code == 400
    assert client.get("/api/songs/..%2F..%2Fetc/midi").status_code == 404
    assert client.delete("/api/songs/missing").status_code == 404


@pytest.mark.skipif(E2E, reason="fake pipeline only")
def test_failed_job_reports_error(tmp_path: Path) -> None:
    def boom(path, model, stage):
        stage("separating")
        raise RuntimeError("separator crashed")
    c = TestClient(create_app(root=tmp_path, run=boom, dist=None))
    sid = c.post("/api/songs", files={"file": ("b.wav", clip_bytes(1), "audio/wav")}).json()["id"]
    job = wait_done(c, sid, timeout=10)
    assert job["status"] == "error" and "separator crashed" in job["error"]
    assert job["stage"] == "separating"
