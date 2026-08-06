"""Thread-safe in-process job state for the API and browser console."""

from __future__ import annotations

import threading
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


class JobStatus(str, Enum):
    QUEUED = "queued"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"


@dataclass(slots=True)
class DetectionJob:
    id: str
    filename: str
    status: JobStatus = JobStatus.QUEUED
    stage: str = "queued"
    progress: int = 0
    created_at: str = field(default_factory=_now)
    started_at: str | None = None
    completed_at: str | None = None
    result: dict[str, Any] | None = None
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["status"] = self.status.value
        return data


class JobStore:
    def __init__(self) -> None:
        self._jobs: dict[str, DetectionJob] = {}
        self._lock = threading.RLock()

    def create(self, job_id: str, filename: str) -> DetectionJob:
        with self._lock:
            job = DetectionJob(id=job_id, filename=filename)
            self._jobs[job_id] = job
            return job

    def get(self, job_id: str) -> DetectionJob | None:
        with self._lock:
            return self._jobs.get(job_id)

    def begin(self, job_id: str) -> None:
        with self._lock:
            job = self._jobs[job_id]
            job.status = JobStatus.RUNNING
            job.stage = "initializing"
            job.progress = 4
            job.started_at = _now()

    def update_progress(self, job_id: str, stage: str, progress: int) -> None:
        with self._lock:
            job = self._jobs[job_id]
            job.stage = stage
            job.progress = max(job.progress, min(progress, 99))

    def complete(self, job_id: str, result: dict[str, Any]) -> None:
        with self._lock:
            job = self._jobs[job_id]
            job.status = JobStatus.COMPLETED
            job.stage = "completed"
            job.progress = 100
            job.completed_at = _now()
            job.result = result

    def fail(self, job_id: str, error: str) -> None:
        with self._lock:
            job = self._jobs[job_id]
            job.status = JobStatus.FAILED
            job.stage = "failed"
            job.completed_at = _now()
            job.error = error


jobs = JobStore()
