"""Tests for job queue persistence, safety checks, and helper utilities."""

from __future__ import annotations

from pathlib import Path
import threading

import pytest

from app.jobs import JobCancelledError, JobManager, StemInfo, sanitize_filename


def test_sanitize_filename_strips_directories_and_bad_chars() -> None:
    assert sanitize_filename("../../evil/song (mix) #1.mp3") == "song_mix_1.mp3"
    assert sanitize_filename("...") == "audio"


def test_job_manager_persists_completed_job_and_builds_zip(tmp_path: Path) -> None:
    uploads = tmp_path / "uploads"
    outputs = tmp_path / "outputs"
    source = tmp_path / "demo.wav"
    source.write_bytes(b"RIFFdemo")

    def fake_runner(job, src_path: Path, out_dir: Path, update_stage):
        update_stage("Separating test stems", 50, 60.0)
        vocals = out_dir / "demo_(Vocals).wav"
        inst = out_dir / "demo_(Instrumental).wav"
        vocals.write_bytes(b"vocals-data")
        inst.write_bytes(b"inst-data")
        return [
            StemInfo(
                label="Vocals",
                filename=vocals.name,
                size_bytes=vocals.stat().st_size,
                url=f"/api/jobs/{job.job_id}/stems/{vocals.name}",
            ),
            StemInfo(
                label="Instrumental",
                filename=inst.name,
                size_bytes=inst.stat().st_size,
                url=f"/api/jobs/{job.job_id}/stems/{inst.name}",
            ),
        ], "cpu"

    manager = JobManager(uploads, outputs, fake_runner)
    job = manager.enqueue(
        source_path=source,
        original_filename="demo.wav",
        preset="2stem",
        preset_label="2 Stems",
        model_name="test-model",
        output_format="wav",
        device_requested="cpu",
        duration_seconds=120.0,
    )

    manager._queue.join()
    fetched = manager.get_job(job.job_id)
    assert fetched is not None
    assert fetched.status == "completed"
    assert fetched.progress_percent == 100
    assert fetched.covered_seconds == 120.0
    assert fetched.device_used == "cpu"
    assert len(fetched.stems) == 2

    assert manager.get_stem_path(job.job_id, "../secret.txt") is None
    assert manager.get_stem_path(job.job_id, "demo_(Vocals).wav") is not None

    zip_path = manager.build_zip(job.job_id)
    assert zip_path is not None and zip_path.is_file()

    # Reload from disk into a fresh JobManager to verify persistence
    manager_reloaded = JobManager(uploads, outputs, fake_runner)
    reloaded_job = manager_reloaded.get_job(job.job_id)
    assert reloaded_job is not None
    assert reloaded_job.status == "completed"
    assert len(reloaded_job.stems) == 2

    assert manager_reloaded.delete_job(job.job_id) is True
    assert manager_reloaded.get_job(job.job_id) is None


def test_cancel_queued_and_running_jobs_cleans_partials_and_allows_retry(tmp_path: Path) -> None:
    uploads = tmp_path / "uploads"
    outputs = tmp_path / "outputs"
    started_event = threading.Event()

    def make_source(job_id: str) -> Path:
        up = uploads / job_id
        up.mkdir(parents=True, exist_ok=True)
        src = up / "song.wav"
        src.write_bytes(b"RIFFdemo")
        return src

    def cancellable_runner(job, src_path: Path, out_dir: Path, update_stage, cancel_event=None):
        if job.job_id == "job1":
            started_event.set()
            (out_dir / "partial.wav").write_bytes(b"partial")
            assert cancel_event is not None
            assert cancel_event.wait(timeout=3.0)
            raise JobCancelledError("Cancelled in test")
        v = out_dir / "song_(Vocals).wav"
        v.write_bytes(b"vocals")
        return [StemInfo("Vocals", v.name, v.stat().st_size, f"/api/jobs/{job.job_id}/stems/{v.name}")], "cpu"

    manager = JobManager(uploads, outputs, cancellable_runner)
    s1 = make_source("job1")
    s2 = make_source("job2")

    j1 = manager.enqueue(
        job_id="job1",
        source_path=s1,
        original_filename="song.wav",
        preset="2stem",
        preset_label="2 Stems",
        model_name="test-model",
        output_format="wav",
        device_requested="cpu",
    )
    assert started_event.wait(timeout=3.0)

    j2 = manager.enqueue(
        job_id="job2",
        source_path=s2,
        original_filename="queued.wav",
        preset="2stem",
        preset_label="2 Stems",
        model_name="test-model",
        output_format="wav",
        device_requested="cpu",
    )

    cancelled_q = manager.cancel_job(j2.job_id)
    assert cancelled_q is not None
    assert cancelled_q.status == "cancelled"

    cancelling_r = manager.cancel_job(j1.job_id)
    assert cancelling_r is not None
    assert cancelling_r.stage == "Cancelling…"

    manager._queue.join()
    assert manager.get_job(j1.job_id).status == "cancelled"
    assert manager.get_job(j1.job_id).stems == []
    assert not (outputs / "job1" / "partial.wav").exists()
    assert manager.get_job(j2.job_id).status == "cancelled"

    retried = manager.retry_job(j2.job_id)
    assert retried is not None
    assert retried.status == "queued"
    manager._queue.join()
    assert manager.get_job(j2.job_id).status == "completed"
