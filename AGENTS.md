# AGENTS.md — AI Agent Guide for StemCraft

This repository (**StemCraft**) was designed, implemented, and tested collaboratively using AI coding agents. This file documents conventions, architecture, hardware constraints, and workflows for AI agents and human contributors working in this codebase.

---

## Project Overview

StemCraft is a **100% local** AI vocal and instrument stem separation studio and CLI:
- **Backend:** Python 3.12+, FastAPI (`app/main.py`), single-worker persistent job queue (`app/jobs.py`)
- **Separation Engine:** `audio-separator` + PyTorch + ONNX Runtime + `static-ffmpeg` (`app/separator_service.py`, `app/ffmpeg_utils.py`)
- **Frontend:** Vanilla HTML/CSS/JS with Light Mode default + Dark theme toggle, curated model selector, and synced Web Audio API multi-stem waveform mixer (`static/`)
- **Launchers & CLI:** `launch.py` (auto-opens browser), `run.ps1` (Windows PowerShell), `separate.py` (CLI)

---

## Development & Verification Commands

### Windows PowerShell (`.venv`)
```powershell
# Run full test suite
.\.venv\Scripts\python.exe -m pytest -v

# Start local studio + open browser
.\run.ps1

# Start headless (no browser tab)
.\.venv\Scripts\python.exe launch.py --no-browser

# List curated models & run CLI separation
.\.venv\Scripts\python.exe separate.py --list-models
.\.venv\Scripts\python.exe separate.py "path\to\song.mp3" --mode 2stem
```

### CI / Linux
```bash
python -m pytest -v
```
`pyproject.toml` sets `pythonpath = ["."]` and `testpaths = ["tests"]`.

---

## Architecture Map

| Path | Responsibility |
| :--- | :--- |
| `app/config.py` | Storage directories, `MODELS` catalog, `PRESETS`, `MODEL_MIRRORS`, `resolve_model_choice()` |
| `app/ffmpeg_utils.py` | Locates system or `static-ffmpeg` `ffmpeg`/`ffprobe`, probes audio duration |
| `app/jobs.py` | `JobRecord`, `JobManager` single-worker queue, `job.json` persistence, `.zip` bundling, retry |
| `app/separator_service.py` | Hardware detection, SHA-256 mirror pre-downloader, low-VRAM tuning, `UnifiedAudioProgress`, CPU fallback |
| `app/main.py` | FastAPI app factory `create_app()`, static UI serving, `/api/*` endpoints |
| `static/index.html`, `styles.css`, `app.js` | Light/Dark studio UI, model cards, progress bar, synced Web Audio stem mixer + waveforms |
| `launch.py` / `run.ps1` | Local server startup and automatic browser launch |
| `separate.py` | Standalone CLI sharing `separate_audio_file()` |
| `tests/` | Offline unit & FastAPI `TestClient` suite |

---

## Critical Invariants & Constraints

1. **Low-VRAM Safety (2 GB GPUs like MX450):**
   - Preserve `LOW_VRAM_THRESHOLD_MB` protections in `app/separator_service.py`: `PYTORCH_NO_CUDA_MEMORY_CACHING=1`, `chunk_duration=180`, Demucs `segment_size=6` & `shifts=0`, RoFormer `batch_size=1`, and automatic CPU fallback in `auto` mode on GPU memory/runtime errors.
   - Keep `JobManager` single-worker so concurrent requests never oversubscribe local VRAM/RAM.
2. **ONNX vs. PyTorch CUDA Routing:**
   - Do not remove `_onnx_cuda_session_works()`. When ONNX Runtime CUDA DLLs are unavailable alongside PyTorch CUDA, `mdx_segment=128` routes MDX-Net models through `onnx2torch` on PyTorch CUDA instead of slow CPU ONNX fallback.
3. **Model Catalog & Fast Mirrors:**
   - Any model added to `MODELS` in `app/config.py` should include its required config/checkpoint filenames (`required_files`), accurate `speed_badge`/`vram_badge`/`size_mb`, and verified URLs in `MODEL_MIRRORS`.
   - Never bypass SHA-256 verification in `ensure_preset_models_downloaded()`.
4. **Unified Monotonic Progress:**
   - Preserve `UnifiedAudioProgress` and `_track_inference_progress` so multi-chunk runs report monotonic `progress_percent` and `covered_seconds` across the whole track (including suppressing MDX `is_match_mix=True` passes and guarding `MDXCSeparator.demix` signature differences).
5. **Security & Git Hygiene:**
   - Preserve filename sanitization (`sanitize_filename`) and directory containment checks (`get_stem_path`).
   - Never commit `uploads/`, `outputs/`, `models/`, `.venv/`, or `*.zip`.
6. **Frontend Simplicity:**
   - Keep `static/` zero-build (plain HTML/CSS/JS) with **Light Mode** as the default theme and `[data-theme="dark"]` supported.
7. **Fast Offline Tests:**
   - Unit and API tests in `tests/` must stay fast and runnable without downloading model weights or requiring a GPU (mock `_build_separator` or inject a fake `JobManager` runner).
