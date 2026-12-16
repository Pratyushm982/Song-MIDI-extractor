"""One background worker: songs are transcribed one at a time (laptop safety, D24)."""

from __future__ import annotations

import queue
import threading
import time
import traceback
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

STAGES = ["queued", "separating", "transcribing", "beats", "hands", "export", "done"]

# run(song_path, model, stage_callback) -> midi path
RunFn = Callable[[Path, str, Callable[[str], None]], Path]


@dataclass
class Job:
    id: str
    path: Path
    model: str
    stage: str = "queued"
    status: str = "queued"  # queued | running | done | error
    error: str = ""
    started: float = field(default_factory=time.time)
    finished: float | None = None

    def view(self) -> dict:
        end = self.finished or time.time()
        return {"id": self.id, "status": self.status, "stage": self.stage,
                "step": STAGES.index(self.stage), "steps": len(STAGES) - 1,
                "model": self.model, "error": self.error,
                "seconds": round(end - self.started, 1)}


class JobRunner:
    def __init__(self, run: RunFn):
        self._run = run
        self._queue: queue.Queue[Job] = queue.Queue()
        self.jobs: dict[str, Job] = {}
        self._lock = threading.Lock()
        threading.Thread(target=self._worker, daemon=True).start()

    def submit(self, sid: str, path: Path, model: str) -> Job:
        with self._lock:
            old = self.jobs.get(sid)
            if old and old.status in ("queued", "running"):
                return old  # the same song twice: keep the job that is already going
            job = Job(sid, path, model)
            self.jobs[sid] = job
        self._queue.put(job)
        return job

    def busy(self, sid: str) -> bool:
        job = self.jobs.get(sid)
        return bool(job and job.status in ("queued", "running"))

    def _worker(self) -> None:
        while True:
            job = self._queue.get()
            job.status = "running"
            try:
                self._run(job.path, job.model, lambda s, job=job: setattr(job, "stage", s))
                job.stage, job.status = "done", "done"
            except Exception as e:  # the job reports the error; the server keeps running
                job.status, job.error = "error", f"{type(e).__name__}: {e}"
                traceback.print_exc()
            job.finished = time.time()
