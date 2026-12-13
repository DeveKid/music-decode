"""Tests for job queue persistence, safety checks, and helper utilities."""

from __future__ import annotations

from pathlib import Path

import pytest

from app.jobs import JobManager, StemInfo, sanitize_filename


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
