"""FastAPI application serving the local stem-separation API and studio UI."""

from __future__ import annotations

import mimetypes
import shutil
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from app.config import (
    ALLOWED_INPUT_EXTENSIONS,
    DEVICE_MODES,
    MODELS,
    OUTPUTS_DIR,
    OUTPUT_FORMATS,
    PRESETS,
    STATIC_DIR,
    UPLOADS_DIR,
    resolve_model_choice,
)
from app.ffmpeg_utils import ensure_ffmpeg_on_path, probe_audio_duration
from app.jobs import JobManager, sanitize_filename
from app.separator_service import detect_hardware, is_model_cached, run_job


def create_app(manager: JobManager | None = None) -> FastAPI:
    """Create and configure the FastAPI instance."""

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        ensure_ffmpeg_on_path()
        UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
        OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
        yield

    application = FastAPI(
        title="StemCraft — Local Stem Separator",
        version="1.0.0",
        lifespan=lifespan,
    )
    application.state.job_manager = manager or JobManager(
        uploads_dir=UPLOADS_DIR,
        outputs_dir=OUTPUTS_DIR,
        runner=run_job,
    )

    if STATIC_DIR.is_dir():
        application.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    def get_manager() -> JobManager:
        return application.state.job_manager

    @application.get("/", include_in_schema=False)
    def index():
        index_path = STATIC_DIR / "index.html"
        if not index_path.is_file():
            raise HTTPException(status_code=404, detail="Frontend assets not found.")
        return FileResponse(index_path)

    @application.get("/api/health")
    def health():
        return detect_hardware()

    @application.get("/api/presets")
    def list_presets():
        return {
            "presets": [
                {
                    "key": p.key,
                    "label": p.label,
                    "description": p.description,
                    "model_name": p.model_name,
                    "expected_stems": list(p.expected_stems),
                }
                for p in PRESETS.values()
            ],
            "models": [
                {
                    "filename": m.filename,
                    "label": m.label,
                    "preset_key": m.preset_key,
                    "architecture": m.architecture,
                    "description": m.description,
                    "speed_badge": m.speed_badge,
                    "vram_badge": m.vram_badge,
                    "size_mb": m.size_mb,
                    "recommended": m.recommended,
                    "cached": is_model_cached(m),
                }
                for m in MODELS.values()
            ],
            "output_formats": list(OUTPUT_FORMATS),
            "device_modes": list(DEVICE_MODES),
        }

    @application.get("/api/jobs")
    def list_jobs():
        jobs = [job.to_dict() for job in get_manager().list_jobs()]
        return {"jobs": jobs}

    @application.post("/api/separate")
    def create_separation_job(
        file: UploadFile = File(...),
        preset: str = Form("2stem"),
        model_name: str = Form(""),
        output_format: str = Form("wav"),
        device: str = Form("auto"),
    ):
        preset_key = preset.strip().lower()
        fmt = output_format.strip().lower()
        device_mode = device.strip().lower()

        if preset_key not in PRESETS:
            raise HTTPException(status_code=400, detail=f"Unsupported preset: {preset}")
        try:
            model_opt = resolve_model_choice(preset_key, model_name or None)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        if fmt not in OUTPUT_FORMATS:
            raise HTTPException(status_code=400, detail=f"Unsupported output format: {output_format}")
        if device_mode not in DEVICE_MODES:
            raise HTTPException(status_code=400, detail=f"Unsupported device mode: {device}")

        original_name = Path(file.filename or "audio.wav").name
        suffix = Path(original_name).suffix.lower()
        if suffix not in ALLOWED_INPUT_EXTENSIONS:
            raise HTTPException(
                status_code=400,
                detail=(
                    f"Unsupported file extension '{suffix or '(none)'}'. "
                    f"Allowed: {', '.join(sorted(ALLOWED_INPUT_EXTENSIONS))}"
                ),
            )

        job_id = uuid.uuid4().hex[:12]
        safe_name = sanitize_filename(original_name)
        job_upload_dir = UPLOADS_DIR / job_id
        job_upload_dir.mkdir(parents=True, exist_ok=True)
        dest_path = job_upload_dir / safe_name

        try:
            with dest_path.open("wb") as out_fp:
                shutil.copyfileobj(file.file, out_fp)
        finally:
            file.file.close()

        if not dest_path.is_file() or dest_path.stat().st_size == 0:
            shutil.rmtree(job_upload_dir, ignore_errors=True)
            raise HTTPException(status_code=400, detail="Uploaded audio file is empty.")

        duration = probe_audio_duration(dest_path)
        preset_cfg = PRESETS[preset_key]
        job = get_manager().enqueue(
            job_id=job_id,
            source_path=dest_path,
            original_filename=original_name,
            preset=preset_cfg.key,
            preset_label=preset_cfg.label,
            model_name=model_opt.filename,
            output_format=fmt,
            device_requested=device_mode,
            duration_seconds=duration,
        )
        return job.to_dict()

    @application.get("/api/jobs/{job_id}")
    def get_job(job_id: str):
        job = get_manager().get_job(job_id)
        if not job:
            raise HTTPException(status_code=404, detail="Job not found.")
        return job.to_dict()

    @application.delete("/api/jobs/{job_id}")
    def delete_job(job_id: str):
        try:
            deleted = get_manager().delete_job(job_id)
        except RuntimeError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        if not deleted:
            raise HTTPException(status_code=404, detail="Job not found.")
        return {"deleted": True, "job_id": job_id}

    @application.post("/api/jobs/{job_id}/cancel")
    def cancel_job(job_id: str):
        try:
            job = get_manager().cancel_job(job_id)
        except RuntimeError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        if not job:
            raise HTTPException(status_code=404, detail="Job not found.")
        return job.to_dict()

    @application.post("/api/jobs/{job_id}/retry")
    def retry_job(job_id: str):
        try:
            job = get_manager().retry_job(job_id)
        except RuntimeError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        if not job:
            raise HTTPException(status_code=404, detail="Job not found.")
        return job.to_dict()

    @application.get("/api/jobs/{job_id}/stems/{filename}")
    def get_stem_audio(
        job_id: str,
        filename: str,
        download: int = Query(0),
    ):
        stem_path = get_manager().get_stem_path(job_id, filename)
        if not stem_path:
            raise HTTPException(status_code=404, detail="Stem file not found.")
        media_type, _ = mimetypes.guess_type(str(stem_path))
        return FileResponse(
            path=stem_path,
            media_type=media_type or "application/octet-stream",
            filename=stem_path.name if download else None,
        )

    @application.get("/api/jobs/{job_id}/download-all")
    def download_all_stems(job_id: str):
        zip_path = get_manager().build_zip(job_id)
        if not zip_path:
            raise HTTPException(status_code=404, detail="Completed stems not found for job.")
        return FileResponse(
            path=zip_path,
            media_type="application/zip",
            filename=zip_path.name,
        )

    return application


app = create_app()
