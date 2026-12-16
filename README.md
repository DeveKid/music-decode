# StemCraft — Local Vocal & Instrument Stem Separator

An open-source, **100% local** audio source separation studio and CLI developed using **AI agents**, built with Python, FastAPI, the Web Audio API, [`audio-separator`](https://github.com/nomadkaraoke/python-audio-separator), PyTorch, and FFmpeg.

Separate songs into isolated **Vocals + Instrumental** or **multi-instrument stems** entirely on your own machine—no cloud uploads, subscriptions, or usage limits.

---

## Demo

https://github.com/user-attachments/assets/249c197e-9ec4-4e31-86f5-cfd86903b8da

> Full screen recording ([`demo.mp4`](demo.mp4) at repository root) showing track upload, AI model selection, live GPU separation progress, synced multi-stem waveform playback, and isolating Vocals vs. Instrumental in real time (click play/unmute for audio).

---

## Features

- **100% Local & Private:** Audio files stay on your machine. Once model weights are cached in `models/`, separation runs completely offline.
- **3 Separation Presets & Curated Model Selector:**
  - `2stem` (**Vocals + Instrumental**): `UVR-MDX-NET-Inst_HQ_3.onnx` (default), `UVR-MDX-NET-Inst_HQ_4.onnx`, `UVR_MDXNET_KARA_2.onnx`, `Mel-Band RoFormer`, `BS-RoFormer`
  - `4stem` (**Vocals, Drums, Bass, Other**): `htdemucs.yaml` (default), `htdemucs_ft.yaml` (4x bag)
  - `6stem` (**Vocals, Drums, Bass, Guitar, Piano, Other**): `htdemucs_6s.yaml`
- **Browser Studio Mixer (Light Mode Default + Dark Toggle):**
  - Clean Light Mode UI with Light/Dark theme switcher
  - Interactive per-stem waveform previews with click-to-seek and live playhead sweep
  - Drag-and-drop upload (`.mp3`, `.wav`, `.flac`, `.m4a`, `.ogg`, `.aac`, `.opus`, `.wma`)
  - Sample-accurate Web Audio API multi-stem playback (`Play`, `Pause`, `Stop`, `Seek`)
  - Per-stem **Volume slider**, **Mute (`M`)**, **Solo (`S`)**
  - Unified monotonic progress bar with seconds covered (`m:ss / m:ss`), **Cancel** for active/queued jobs, persistent job history, **Retry**, individual downloads, and **Download All (.zip)**
- **Low-VRAM Friendly (2 GB+ GPUs):**
  - Automatically tunes chunk/segment sizes, enables mixed precision (`autocast`), disables PyTorch CUDA caching when VRAM ≤ 3 GB, and falls back to CPU if GPU memory limits are hit
  - Automatically accelerates MDX-Net models on PyTorch CUDA when ONNX Runtime CUDA DLLs are unavailable
- **Fast Mirror Pre-Downloader:** Downloads missing models from SHA-256–verified HuggingFace mirrors with live progress reporting before invoking `audio-separator`.
- **CLI Mode:** Separate tracks directly from the terminal via `separate.py`.

---

## Requirements

- **Python:** 3.12+ (64-bit recommended)
- **FFmpeg:** Bundled automatically via `static-ffmpeg` (or uses system `ffmpeg`/`ffprobe` if already on `PATH`)
- **Hardware:**
  - **Optional NVIDIA GPU (CUDA):** Greatly speeds up separation (tested on 2 GB VRAM MX450 with `low_vram_mode`)
  - **CPU:** Works out of the box with 8–16 GB RAM

---

## Installation (Fresh Clone)

### 1. Clone the repository

```bash
git clone https://github.com/DeveKid/stemcraft.git
cd stemcraft
```

### 2. Create a virtual environment

**Windows (PowerShell):**
```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
```

**macOS / Linux:**
```bash
python3 -m venv .venv
./.venv/bin/python -m pip install --upgrade pip
```

### 3. Install PyTorch + Project Dependencies

Choose **either** GPU (NVIDIA CUDA) **or** CPU-only:

#### Option A: NVIDIA GPU (CUDA 12.6 — Windows / Linux)
```powershell
# Windows PowerShell
.\.venv\Scripts\python.exe -m pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu126
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```
*(Note: If you encounter CUDA 13 vs. CUDA 12 DLL warnings from `onnxruntime-gpu==1.32.0`, the app automatically switches 2-stem MDX inference to PyTorch CUDA 12.6—or you can pin `onnxruntime-gpu==1.24.4` for CUDA 12.)*

#### Option B: CPU-Only (Windows / macOS / Linux)
```bash
# Install standard PyTorch first, then audio-separator (CPU) and web/CLI deps
pip install torch torchaudio
pip install audio-separator audioread fastapi "uvicorn[standard]" python-multipart static-ffmpeg soundfile numpy pytest httpx
```

---

## Usage

### Run the Web UI + Backend (Auto-Opens Browser)

**Windows PowerShell:**
```powershell
.\run.ps1
```

**Or cross-platform via Python launcher:**
```bash
# Windows: .\.venv\Scripts\python.exe launch.py
python launch.py
```

The browser opens automatically at **http://127.0.0.1:8000** once the backend is ready (pass `--no-browser` / `-NoBrowser` to skip opening a tab).

> **First run note:** The first time you use each preset (`2stem`, `4stem`, or `6stem`), the app downloads and caches its model weights into `models/` (~64 MB – ~85 MB). Subsequent runs are 100% offline.

---

### Run via CLI (`separate.py`)

```powershell
# Separate into Vocals + Instrumental (WAV)
.\.venv\Scripts\python.exe separate.py "C:\path\to\song.mp3" --mode 2stem

# Separate into 4 stems (Vocals, Drums, Bass, Other) as MP3
.\.venv\Scripts\python.exe separate.py "C:\path\to\song.mp3" --mode 4stem --format mp3

# Separate into 6 stems (+ Guitar, Piano) forced onto CPU
.\.venv\Scripts\python.exe separate.py "C:\path\to\song.mp3" --mode 6stem --device cpu

# Custom output folder
.\.venv\Scripts\python.exe separate.py "C:\path\to\song.mp3" --mode 2stem --out-dir ".\my_stems"
```

---

## REST API Endpoints

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/api/health` | Local CPU, CUDA GPU, ONNX Runtime, and FFmpeg diagnostics |
| `GET` | `/api/presets` | Available separation presets, output formats, and device modes |
| `POST` | `/api/separate` | Multipart upload (`file`, `preset`, `model_name`, `output_format`, `device`) |
| `GET` | `/api/jobs` | List persisted separation jobs |
| `GET` | `/api/jobs/{job_id}` | Poll job status, stage progress, and stem URLs |
| `POST` | `/api/jobs/{job_id}/cancel` | Cancel a queued or running separation job |
| `POST` | `/api/jobs/{job_id}/retry` | Retry a failed, cancelled, or completed job |
| `GET` | `/api/jobs/{job_id}/stems/{filename}` | Stream or download (`?download=1`) an individual stem |
| `GET` | `/api/jobs/{job_id}/download-all` | Download all stems for a job as a `.zip` archive |
| `DELETE` | `/api/jobs/{job_id}` | Delete uploaded input and separated stem outputs |

---

## Project Structure

```text
stemcraft/
├── app/
│   ├── config.py             # Paths, presets, and HuggingFace mirror map
│   ├── ffmpeg_utils.py       # FFmpeg/FFprobe discovery and duration probing
│   ├── jobs.py               # Persistent single-worker queue & zip builder
│   ├── main.py               # FastAPI server and REST endpoints
│   └── separator_service.py  # Model pre-downloader, low-VRAM tuning & separation
├── static/
│   ├── index.html            # Web UI layout
│   ├── styles.css            # Light mode default + Dark theme
│   └── app.js                # Upload, model selector, polling, and Web Audio mixer
├── tests/                    # Automated pytest suite
├── AGENTS.md                 # Architecture & guidelines for AI coding agents
├── demo.mp4                  # Screen recording demo (with audio)
├── launch.py                 # Cross-platform launcher (auto-opens browser)
├── separate.py               # CLI entry point
├── run.ps1                   # Windows PowerShell launcher
└── requirements.txt          # Python dependencies
```

---

## Running Tests

```powershell
.\.venv\Scripts\python.exe -m pytest -v
```

---

## Built with AI Agents

This project was designed, implemented, tested, and documented using AI coding agents. See [AGENTS.md](AGENTS.md) for architecture invariants, hardware constraints, and agent/contributor conventions.

---

## License & Third-Party Models

- Application code in this repository is licensed under the **[MIT License](LICENSE)**.
- Pretrained model weights (`UVR-MDX-NET-Inst_HQ_3.onnx`, `HTDemucs`) are **not** bundled in this repository; they are downloaded on demand by the user and remain subject to their respective upstream model licenses and [`audio-separator`](https://github.com/nomadkaraoke/python-audio-separator) / [`demucs`](https://github.com/facebookresearch/demucs) terms.
