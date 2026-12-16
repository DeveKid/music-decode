"""API integration tests for FastAPI endpoints and validation."""

from __future__ import annotations

import io
from pathlib import Path

from fastapi.testclient import TestClient

from app.jobs import JobManager, StemInfo
from app.main import create_app


def _make_test_client(tmp_path: Path, monkeypatch) -> TestClient:
    uploads = tmp_path / "uploads"
    outputs = tmp_path / "outputs"
    monkeypatch.setattr("app.main.UPLOADS_DIR", uploads)
    monkeypatch.setattr("app.main.OUTPUTS_DIR", outputs)

    def fake_runner(job, src_path: Path, out_dir: Path, update_stage):
        update_stage("Separating in test")
        v_path = out_dir / "track_(Vocals).wav"
        i_path = out_dir / "track_(Instrumental).wav"
        v_path.write_bytes(b"RIFFvocals")
        i_path.write_bytes(b"RIFFinst")
        return [
            StemInfo("Vocals", v_path.name, v_path.stat().st_size, f"/api/jobs/{job.job_id}/stems/{v_path.name}"),
            StemInfo("Instrumental", i_path.name, i_path.stat().st_size, f"/api/jobs/{job.job_id}/stems/{i_path.name}"),
        ], "cpu"

    manager = JobManager(uploads, outputs, fake_runner)
    app = create_app(manager=manager)
    return TestClient(app)


def test_health_and_presets_endpoints(tmp_path: Path, monkeypatch) -> None:
    with _make_test_client(tmp_path, monkeypatch) as client:
        health = client.get("/api/health")
        assert health.status_code == 200
        body = health.json()
        assert "gpu" in body
        assert "ffmpeg" in body

        presets = client.get("/api/presets")
        assert presets.status_code == 200
        payload = presets.json()
        keys = [p["key"] for p in payload["presets"]]
        assert keys == ["2stem", "4stem", "6stem"]
        model_names = [m["filename"] for m in payload["models"]]
        assert "UVR-MDX-NET-Inst_HQ_3.onnx" in model_names
        assert "htdemucs.yaml" in model_names
        assert "model_bs_roformer_ep_317_sdr_12.9755.ckpt" in model_names


def test_upload_validation_and_job_lifecycle(tmp_path: Path, monkeypatch) -> None:
    with _make_test_client(tmp_path, monkeypatch) as client:
        bad = client.post(
            "/api/separate",
            files={"file": ("notes.txt", io.BytesIO(b"hello"), "text/plain")},
            data={"preset": "2stem", "output_format": "wav", "device": "cpu"},
        )
        assert bad.status_code == 400

        wrong_model = client.post(
            "/api/separate",
            files={"file": ("track.wav", io.BytesIO(b"RIFF1234"), "audio/wav")},
            data={
                "preset": "2stem",
                "model_name": "htdemucs.yaml",
                "output_format": "wav",
                "device": "cpu",
            },
        )
        assert wrong_model.status_code == 400

        res = client.post(
            "/api/separate",
            files={"file": ("track.wav", io.BytesIO(b"RIFF1234"), "audio/wav")},
            data={
                "preset": "2stem",
                "model_name": "UVR-MDX-NET-Inst_HQ_4.onnx",
                "output_format": "wav",
                "device": "cpu",
            },
        )
        assert res.status_code == 200
        assert res.json()["model_name"] == "UVR-MDX-NET-Inst_HQ_4.onnx"
        job_id = res.json()["job_id"]

        client.app.state.job_manager._queue.join()

        status_res = client.get(f"/api/jobs/{job_id}")
        assert status_res.status_code == 200
        job = status_res.json()
        assert job["status"] == "completed"
        assert len(job["stems"]) == 2

        stem_res = client.get(job["stems"][0]["url"])
        assert stem_res.status_code == 200
        assert stem_res.content == b"RIFFvocals"

        zip_res = client.get(f"/api/jobs/{job_id}/download-all")
        assert zip_res.status_code == 200
        assert zip_res.headers["content-type"] == "application/zip"

        retry_res = client.post(f"/api/jobs/{job_id}/retry")
        assert retry_res.status_code == 200
        assert retry_res.json()["status"] in ("queued", "running", "completed")
        client.app.state.job_manager._queue.join()
        assert client.get(f"/api/jobs/{job_id}").json()["status"] == "completed"

        cancel_completed = client.post(f"/api/jobs/{job_id}/cancel")
        assert cancel_completed.status_code == 409

        del_res = client.delete(f"/api/jobs/{job_id}")
        assert del_res.status_code == 200
        assert client.get(f"/api/jobs/{job_id}").status_code == 404

        index_res = client.get("/")
        assert index_res.status_code == 200
        assert "quick-mix-bar" not in index_res.text
