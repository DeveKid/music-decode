"""Background job queue and persistent metadata store for local stem separation."""

from __future__ import annotations

import inspect
import json
import queue
import re
import shutil
import threading
import time
import uuid
import zipfile
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable


_SAFE_FILENAME_RE = re.compile(r"[^A-Za-z0-9._-]+")


def sanitize_filename(name: str) -> str:
    """Return a safe filesystem basename stripped of directory components."""
    base = Path(name).name.strip() or "audio"
    cleaned = _SAFE_FILENAME_RE.sub("_", base).strip("._")
    return cleaned or "audio"


@dataclass
class StemInfo:
    """Metadata for a single separated audio stem."""

    label: str
    filename: str
    size_bytes: int
    url: str


@dataclass
class JobRecord:
    """Persistent state for one stem separation job."""

    job_id: str
    original_filename: str
    preset: str
    preset_label: str
    model_name: str
    output_format: str
    device_requested: str
    device_used: str | None = None
    status: str = "queued"
    stage: str = "Queued"
    created_at: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    started_at: str | None = None
    elapsed_seconds: float | None = None
    duration_seconds: float | None = None
    covered_seconds: float = 0.0
    progress_percent: int = 0
    error: str | None = None
    stems: list[StemInfo] = field(default_factory=list)

    def to_dict(self) -> dict:
        data = asdict(self)
        return data

    @classmethod
    def from_dict(cls, data: dict) -> JobRecord:
        stems = [StemInfo(**item) for item in data.get("stems", [])]
        return cls(
            job_id=data["job_id"],
            original_filename=data["original_filename"],
            preset=data["preset"],
            preset_label=data.get("preset_label", data["preset"]),
            model_name=data.get("model_name", ""),
            output_format=data.get("output_format", "wav"),
            device_requested=data.get("device_requested", "auto"),
            device_used=data.get("device_used"),
            status=data.get("status", "failed"),
            stage=data.get("stage", ""),
            created_at=data.get("created_at", ""),
            started_at=data.get("started_at"),
            elapsed_seconds=data.get("elapsed_seconds"),
            duration_seconds=data.get("duration_seconds"),
            covered_seconds=float(data.get("covered_seconds") or 0.0),
            progress_percent=int(data.get("progress_percent") or 0),
            error=data.get("error"),
            stems=stems,
        )


class JobCancelledError(Exception):
    """Raised cooperatively when a user cancels an active separation job."""


ProgressCallback = Callable[[str, int | None, float | None], None]
RunnerFn = Callable[..., tuple[list[StemInfo], str]]


class JobManager:
    """Single-worker persistent queue so local GPU/RAM is never oversubscribed."""

    def __init__(self, uploads_dir: Path, outputs_dir: Path, runner: RunnerFn) -> None:
        self._uploads_dir = uploads_dir
        self._outputs_dir = outputs_dir
        self._runner = runner
        self._lock = threading.Lock()
        self._queue: queue.Queue[tuple[str, Path]] = queue.Queue()
        self._jobs: dict[str, JobRecord] = {}
        self._cancel_events: dict[str, threading.Event] = {}

        self._uploads_dir.mkdir(parents=True, exist_ok=True)
        self._outputs_dir.mkdir(parents=True, exist_ok=True)
        self._load_existing_jobs()

        self._worker = threading.Thread(
            target=self._worker_loop, name="stem-worker", daemon=True
        )
        self._worker.start()

    def _job_meta_path(self, job_id: str) -> Path:
        return self._outputs_dir / job_id / "job.json"

    def _save_job(self, job: JobRecord) -> None:
        job_dir = self._outputs_dir / job.job_id
        job_dir.mkdir(parents=True, exist_ok=True)
        meta_path = self._job_meta_path(job.job_id)
        tmp_path = meta_path.with_suffix(".tmp")
        tmp_path.write_text(json.dumps(job.to_dict(), indent=2), encoding="utf-8")
        tmp_path.replace(meta_path)

    def _load_existing_jobs(self) -> None:
        for meta_path in self._outputs_dir.glob("*/job.json"):
            try:
                data = json.loads(meta_path.read_text(encoding="utf-8"))
                job = JobRecord.from_dict(data)
                if job.status in ("queued", "running"):
                    job.status = "failed"
                    job.stage = "Interrupted by server restart"
                    job.error = "Job was interrupted before completion."
                    self._save_job(job)
                self._jobs[job.job_id] = job
            except (OSError, ValueError, KeyError):
                continue

    def enqueue(
        self,
        *,
        source_path: Path,
        original_filename: str,
        preset: str,
        preset_label: str,
        model_name: str,
        output_format: str,
        device_requested: str,
        duration_seconds: float | None = None,
        job_id: str | None = None,
    ) -> JobRecord:
        job_id = job_id or uuid.uuid4().hex[:12]
        job = JobRecord(
            job_id=job_id,
            original_filename=original_filename,
            preset=preset,
            preset_label=preset_label,
            model_name=model_name,
            output_format=output_format,
            device_requested=device_requested,
            duration_seconds=duration_seconds,
        )
        with self._lock:
            self._jobs[job_id] = job
            self._cancel_events[job_id] = threading.Event()
            self._save_job(job)
        self._queue.put((job_id, source_path))
        return job

    def get_job(self, job_id: str) -> JobRecord | None:
        with self._lock:
            return self._jobs.get(job_id)

    def list_jobs(self) -> list[JobRecord]:
        with self._lock:
            jobs = list(self._jobs.values())
        jobs.sort(key=lambda j: j.created_at, reverse=True)
        return jobs

    def delete_job(self, job_id: str) -> bool:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                return False
            if job.status in ("queued", "running"):
                raise RuntimeError("Cannot delete a job while it is queued or running.")
            self._jobs.pop(job_id, None)
            self._cancel_events.pop(job_id, None)

        shutil.rmtree(self._outputs_dir / job_id, ignore_errors=True)
        shutil.rmtree(self._uploads_dir / job_id, ignore_errors=True)
        return True

    def cancel_job(self, job_id: str) -> JobRecord | None:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                return None
            if job.status not in ("queued", "running"):
                raise RuntimeError(f"Job cannot be cancelled in '{job.status}' state.")
            event = self._cancel_events.setdefault(job_id, threading.Event())
            event.set()
            if job.status == "queued":
                job.status = "cancelled"
                job.stage = "Cancelled"
                job.error = None
            else:
                job.stage = "Cancelling…"
            self._save_job(job)
            return job

    def retry_job(self, job_id: str) -> JobRecord | None:
        upload_dir = self._uploads_dir / job_id
        sources = [p for p in upload_dir.iterdir() if p.is_file()] if upload_dir.is_dir() else []
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                return None
            if job.status in ("queued", "running"):
                raise RuntimeError("Job is already queued or running.")
            if not sources:
                raise RuntimeError("Original uploaded audio file is no longer available.")
            source_path = sources[0]
            self._cancel_events[job_id] = threading.Event()
            job.status = "queued"
            job.stage = "Queued for retry"
            job.error = None
            job.started_at = None
            job.elapsed_seconds = None
            job.covered_seconds = 0.0
            job.progress_percent = 0
            job.device_used = None
            job.stems = []
            self._save_job(job)

        self._queue.put((job_id, source_path))
        return job

    def get_stem_path(self, job_id: str, filename: str) -> Path | None:
        job = self.get_job(job_id)
        if not job:
            return None
        safe_name = Path(filename).name
        if not any(stem.filename == safe_name for stem in job.stems):
            return None
        path = (self._outputs_dir / job_id / safe_name).resolve()
        expected_dir = (self._outputs_dir / job_id).resolve()
        if path.parent != expected_dir or not path.is_file():
            return None
        return path

    def build_zip(self, job_id: str) -> Path | None:
        job = self.get_job(job_id)
        if not job or job.status != "completed" or not job.stems:
            return None
        job_dir = self._outputs_dir / job_id
        zip_path = job_dir / f"{Path(sanitize_filename(job.original_filename)).stem}_stems.zip"
        with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for stem in job.stems:
                stem_path = job_dir / stem.filename
                if stem_path.is_file():
                    zf.write(stem_path, arcname=stem.filename)
        return zip_path

    def _update_stage(
        self,
        job_id: str,
        stage: str,
        progress_percent: int | None = None,
        covered_seconds: float | None = None,
    ) -> None:
        with self._lock:
            job = self._jobs.get(job_id)
            event = self._cancel_events.get(job_id)
            if job:
                if event and event.is_set():
                    return
                job.stage = stage
                if progress_percent is not None:
                    job.progress_percent = max(0, min(100, int(progress_percent)))
                if covered_seconds is not None:
                    job.covered_seconds = round(max(0.0, float(covered_seconds)), 1)
                self._save_job(job)

    def _cleanup_partial_outputs(self, out_dir: Path) -> None:
        for item in out_dir.iterdir():
            if item.name in ("job.json", "job.tmp"):
                continue
            if item.is_dir():
                shutil.rmtree(item, ignore_errors=True)
            else:
                item.unlink(missing_ok=True)

    def _invoke_runner(
        self,
        job: JobRecord,
        source_path: Path,
        out_dir: Path,
        cancel_event: threading.Event,
    ) -> tuple[list[StemInfo], str]:
        cb = lambda msg, pct=None, cov=None: self._update_stage(
            job.job_id, msg, pct, cov
        )
        params = inspect.signature(self._runner).parameters
        if "cancel_event" in params:
            return self._runner(job, source_path, out_dir, cb, cancel_event=cancel_event)
        return self._runner(job, source_path, out_dir, cb)

    def _worker_loop(self) -> None:
        while True:
            job_id, source_path = self._queue.get()
            started = time.perf_counter()
            cancel_event = self._cancel_events.get(job_id)
            try:
                with self._lock:
                    job = self._jobs.get(job_id)
                    if not job:
                        continue
                    cancel_event = self._cancel_events.setdefault(job_id, threading.Event())
                    if job.status == "cancelled" or cancel_event.is_set():
                        job.status = "cancelled"
                        job.stage = "Cancelled"
                        job.error = None
                        self._save_job(job)
                        continue
                    job.status = "running"
                    job.started_at = datetime.now(timezone.utc).isoformat()
                    job.stage = "Preparing model & audio"
                    job.progress_percent = 0
                    job.covered_seconds = 0.0
                    self._save_job(job)

                out_dir = self._outputs_dir / job_id
                out_dir.mkdir(parents=True, exist_ok=True)
                stems, device_used = self._invoke_runner(
                    job, source_path, out_dir, cancel_event
                )

                if cancel_event.is_set():
                    raise JobCancelledError("Cancelled by user.")

                elapsed = round(time.perf_counter() - started, 2)
                with self._lock:
                    job.status = "completed"
                    job.stage = "Completed"
                    job.progress_percent = 100
                    if job.duration_seconds is not None:
                        job.covered_seconds = round(job.duration_seconds, 1)
                    job.stems = stems
                    job.device_used = device_used
                    job.elapsed_seconds = elapsed
                    self._save_job(job)
            except JobCancelledError:
                elapsed = round(time.perf_counter() - started, 2)
                self._cleanup_partial_outputs(self._outputs_dir / job_id)
                with self._lock:
                    job = self._jobs.get(job_id)
                    if job:
                        job.status = "cancelled"
                        job.stage = "Cancelled"
                        job.error = None
                        job.stems = []
                        job.elapsed_seconds = elapsed
                        self._save_job(job)
            except Exception as exc:  # noqa: BLE001
                elapsed = round(time.perf_counter() - started, 2)
                was_cancelled = bool(cancel_event and cancel_event.is_set())
                if was_cancelled:
                    self._cleanup_partial_outputs(self._outputs_dir / job_id)
                with self._lock:
                    job = self._jobs.get(job_id)
                    if job:
                        if was_cancelled:
                            job.status = "cancelled"
                            job.stage = "Cancelled"
                            job.error = None
                            job.stems = []
                        else:
                            job.status = "failed"
                            job.stage = "Failed"
                            job.error = str(exc)
                        job.elapsed_seconds = elapsed
                        self._save_job(job)
            finally:
                self._queue.task_done()
