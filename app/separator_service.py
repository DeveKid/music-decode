"""Local audio source separation service built on audio-separator and PyTorch/ONNX."""

from __future__ import annotations

import contextlib
import gc
import hashlib
import importlib.resources
import json
import os
import re
import time
from pathlib import Path
from typing import Callable, Iterator

from app.config import (
    LOW_VRAM_THRESHOLD_MB,
    MODELS_DIR,
    MODEL_MIRRORS,
    PRESETS,
    SeparationPreset,
)
from app.ffmpeg_utils import ensure_ffmpeg_on_path
from app.jobs import JobRecord, StemInfo


_STEM_ORDER = {
    "Vocals": 0,
    "Instrumental": 1,
    "Drums": 2,
    "Bass": 3,
    "Guitar": 4,
    "Piano": 5,
    "Other": 6,
}

_STEM_LABEL_RE = re.compile(
    r"\((Vocals|Instrumental|Drums|Bass|Guitar|Piano|Other)\)", re.IGNORECASE
)


def _onnx_cuda_session_works() -> bool:
    """Check whether ONNX Runtime CUDAExecutionProvider can actually load its CUDA DLLs."""
    try:
        import onnxruntime as ort

        if "CUDAExecutionProvider" not in ort.get_available_providers():
            return False
        if os.name == "nt":
            import ctypes

            major_minor = tuple(int(p) for p in ort.__version__.split(".")[:2])
            dll_name = "cublasLt64_13.dll" if major_minor >= (1, 26) else "cublasLt64_12.dll"
            try:
                ctypes.WinDLL(dll_name)
                return True
            except OSError:
                return False
        return True
    except Exception:  # noqa: BLE001
        return False


def detect_hardware() -> dict:
    """Return local CPU, CUDA GPU, ONNX Runtime, and FFmpeg status."""
    ffmpeg_status = ensure_ffmpeg_on_path()

    cuda_available = False
    gpu_name: str | None = None
    vram_mb: int | None = None
    low_vram_mode = False

    try:
        import torch

        cuda_available = bool(torch.cuda.is_available())
        if cuda_available:
            gpu_name = torch.cuda.get_device_name(0)
            vram_mb = int(torch.cuda.get_device_properties(0).total_memory // (1024 * 1024))
            low_vram_mode = vram_mb <= LOW_VRAM_THRESHOLD_MB
    except Exception:  # noqa: BLE001
        pass

    onnx_cuda_available = _onnx_cuda_session_works() if cuda_available else False

    return {
        "cpu_cores": os.cpu_count() or 1,
        "gpu": {
            "cuda_available": cuda_available,
            "name": gpu_name,
            "vram_mb": vram_mb,
            "low_vram_mode": low_vram_mode,
        },
        "onnx_cuda_available": onnx_cuda_available,
        "ffmpeg": {
            "available": ffmpeg_status.available,
            "ffmpeg_path": ffmpeg_status.ffmpeg_path,
            "ffprobe_path": ffmpeg_status.ffprobe_path,
        },
    }


def extract_stem_label(filename: str) -> str:
    """Extract a clean stem display label from an audio-separator output filename."""
    match = _STEM_LABEL_RE.search(filename)
    if match:
        return match.group(1).capitalize()
    stem_lower = filename.lower()
    for name in _STEM_ORDER:
        if name.lower() in stem_lower:
            return name
    return Path(filename).stem


def _is_gpu_memory_error(exc: Exception) -> bool:
    msg = str(exc).lower()
    return any(
        token in msg
        for token in (
            "out of memory",
            "cuda error",
            "cudnn",
            "cublas",
            "cudart",
            "cudaexecutionprovider",
            "onnxruntimeerror",
        )
    )


def _clear_cuda_cache() -> None:
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:  # noqa: BLE001
        pass


def _load_expected_checksums() -> dict[str, str]:
    """Load official SHA-256 checksums bundled with audio-separator."""
    try:
        raw = (
            importlib.resources.files("audio_separator")
            .joinpath("model-checksums.json")
            .read_text(encoding="utf-8")
        )
        return json.loads(raw).get("sha256", {})
    except Exception:  # noqa: BLE001
        return {}


def _sha256_matches(path: Path, expected_sha256: str | None) -> bool:
    """Verify SHA-256 checksum when an expected hash is known."""
    if not expected_sha256:
        return True
    digest = hashlib.sha256()
    with path.open("rb") as fp:
        for block in iter(lambda: fp.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest().lower() == expected_sha256.lower()


def ensure_preset_models_downloaded(
    preset: SeparationPreset,
    stage_callback: Callable[[str], None] | None = None,
) -> None:
    """Download missing preset models from fast HuggingFace mirrors with SHA-256 checks."""
    import requests

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    for stale in MODELS_DIR.glob("*.partial"):
        stale.unlink(missing_ok=True)

    checksums = _load_expected_checksums()

    for filename in preset.required_files:
        target = MODELS_DIR / filename
        expected = checksums.get(filename)
        if target.is_file() and _sha256_matches(target, expected):
            continue
        if target.is_file():
            target.unlink(missing_ok=True)

        mirrors = MODEL_MIRRORS.get(filename, ())
        for url in mirrors:
            partial = MODELS_DIR / f"{filename}.{os.getpid()}.partial"
            try:
                with requests.get(url, stream=True, timeout=(15, 60)) as resp:
                    resp.raise_for_status()
                    total = int(resp.headers.get("content-length", 0) or 0)
                    downloaded = 0
                    started = time.perf_counter()
                    last_notify = 0.0

                    with partial.open("wb") as fp:
                        for chunk in resp.iter_content(chunk_size=1024 * 256):
                            if not chunk:
                                continue
                            fp.write(chunk)
                            downloaded += len(chunk)
                            now = time.perf_counter()
                            if stage_callback and (now - last_notify >= 0.5 or (total and downloaded >= total)):
                                last_notify = now
                                speed_mb = downloaded / max(now - started, 0.01) / (1024 * 1024)
                                done_mb = downloaded / (1024 * 1024)
                                if total > 0:
                                    pct = min(100, int(downloaded * 100 / total))
                                    total_mb = total / (1024 * 1024)
                                    stage_callback(
                                        f"Downloading {filename}: {pct}% ({done_mb:.1f}/{total_mb:.1f} MB @ {speed_mb:.2f} MB/s)"
                                    )
                                else:
                                    stage_callback(
                                        f"Downloading {filename}: {done_mb:.1f} MB @ {speed_mb:.2f} MB/s"
                                    )

                if not _sha256_matches(partial, expected):
                    partial.unlink(missing_ok=True)
                    continue
                os.replace(partial, target)
                break
            except Exception:  # noqa: BLE001
                partial.unlink(missing_ok=True)
                continue


def _build_separator(
    *,
    preset: SeparationPreset,
    output_dir: Path,
    output_format: str,
    use_gpu: bool,
    low_vram: bool,
    stage_callback: Callable[[str], None] | None = None,
):
    from audio_separator.separator import Separator

    ensure_preset_models_downloaded(preset, stage_callback=stage_callback)

    if use_gpu and low_vram:
        os.environ["PYTORCH_NO_CUDA_MEMORY_CACHING"] = "1"
    else:
        os.environ.pop("PYTORCH_NO_CUDA_MEMORY_CACHING", None)

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)

    onnx_cuda_ready = _onnx_cuda_session_works() if use_gpu else False
    # If ONNX Runtime CUDA cannot load its CUDA DLLs, segment_size=128 triggers
    # onnx2torch on PyTorch CUDA (much faster on MX450 than CPU ONNX fallback).
    mdx_segment = 128 if (use_gpu and not onnx_cuda_ready) else 256

    mdx_params = {
        "hop_length": 1024,
        "segment_size": mdx_segment,
        "overlap": 0.25,
        "batch_size": 1,
        "enable_denoise": False,
    }
    demucs_params = {
        "segment_size": 6 if (use_gpu and low_vram) else "Default",
        "shifts": 0 if (use_gpu and low_vram) else 1,
        "overlap": 0.25,
        "segments_enabled": True,
    }

    separator = Separator(
        model_file_dir=str(MODELS_DIR),
        output_dir=str(output_dir),
        output_format=output_format.upper(),
        sample_rate=44100,
        use_autocast=bool(use_gpu),
        chunk_duration=180 if (use_gpu and low_vram) else None,
        mdx_params=mdx_params,
        demucs_params=demucs_params,
    )

    if not use_gpu:
        separator.torch_device = separator.torch_device_cpu
        separator.onnx_execution_provider = ["CPUExecutionProvider"]

    separator.load_model(model_filename=preset.model_name)
    return separator


@contextlib.contextmanager
def _track_inference_progress(
    stage_callback: Callable[[str], None] | None,
    base_label: str,
) -> Iterator[None]:
    """Forward MDX chunk tqdm updates to stage_callback cleanly."""
    if not stage_callback:
        yield
        return

    try:
        import audio_separator.separator.architectures.mdx_separator as mdx_mod
    except Exception:  # noqa: BLE001
        yield
        return

    orig_tqdm = mdx_mod.tqdm
    last_emit = 0.0

    class ProgressTqdm(orig_tqdm):
        def update(self, n: int = 1):
            nonlocal last_emit
            res = super().update(n)
            now = time.perf_counter()
            if self.total and (now - last_emit >= 0.5 or self.n >= self.total):
                last_emit = now
                pct = min(100, int(self.n * 100 / self.total))
                stage_callback(f"{base_label}: {pct}% ({self.n}/{self.total})")
            return res

    mdx_mod.tqdm = ProgressTqdm
    try:
        yield
    finally:
        mdx_mod.tqdm = orig_tqdm


def _run_separation_pass(
    *,
    preset: SeparationPreset,
    source_path: Path,
    output_dir: Path,
    output_format: str,
    use_gpu: bool,
    low_vram: bool,
    device_tag: str,
    notify: Callable[[str], None],
) -> list[str]:
    notify(f"Loading {preset.model_name} on {device_tag}")
    separator = _build_separator(
        preset=preset,
        output_dir=output_dir,
        output_format=output_format,
        use_gpu=use_gpu,
        low_vram=low_vram,
        stage_callback=notify,
    )
    base_label = f"Separating stems on {device_tag} ({preset.label})"
    notify(base_label)
    with _track_inference_progress(notify, base_label):
        return separator.separate(str(source_path))


def separate_audio_file(
    *,
    source_path: Path,
    output_dir: Path,
    preset_key: str,
    output_format: str = "wav",
    device_mode: str = "auto",
    job_id: str | None = None,
    stage_callback: Callable[[str], None] | None = None,
) -> tuple[list[StemInfo], str]:
    """Run local stem separation and return ordered StemInfo entries + device label."""
    if preset_key not in PRESETS:
        raise ValueError(f"Unknown preset '{preset_key}'. Expected one of: {', '.join(PRESETS)}")

    preset = PRESETS[preset_key]
    hw = detect_hardware()
    if not hw["ffmpeg"]["available"]:
        raise RuntimeError("FFmpeg was not found on PATH or in static-ffmpeg.")

    cuda_available = bool(hw["gpu"]["cuda_available"])
    low_vram = bool(hw["gpu"]["low_vram_mode"])

    if device_mode == "gpu" and not cuda_available:
        raise RuntimeError("GPU mode requested, but CUDA is not available on this machine.")

    try_gpu = cuda_available and device_mode in ("auto", "gpu")

    def notify(msg: str) -> None:
        if stage_callback:
            stage_callback(msg)

    raw_outputs: list[str]
    device_used: str

    if try_gpu:
        gpu_label = f"cuda ({hw['gpu']['name']})"
        if low_vram:
            gpu_label += " [low-VRAM]"
        try:
            raw_outputs = _run_separation_pass(
                preset=preset,
                source_path=source_path,
                output_dir=output_dir,
                output_format=output_format,
                use_gpu=True,
                low_vram=low_vram,
                device_tag="GPU",
                notify=notify,
            )
            device_used = gpu_label
        except Exception as exc:  # noqa: BLE001
            _clear_cuda_cache()
            if device_mode == "gpu" or not _is_gpu_memory_error(exc):
                raise
            for leftover in output_dir.glob(f"*.{output_format.lower()}"):
                leftover.unlink(missing_ok=True)
            notify("GPU memory/runtime limit hit; retrying cleanly on CPU")
            raw_outputs = _run_separation_pass(
                preset=preset,
                source_path=source_path,
                output_dir=output_dir,
                output_format=output_format,
                use_gpu=False,
                low_vram=False,
                device_tag="CPU",
                notify=notify,
            )
            device_used = "cpu (auto-fallback)"
        finally:
            _clear_cuda_cache()
    else:
        raw_outputs = _run_separation_pass(
            preset=preset,
            source_path=source_path,
            output_dir=output_dir,
            output_format=output_format,
            use_gpu=False,
            low_vram=False,
            device_tag="CPU",
            notify=notify,
        )
        device_used = "cpu"

    stems: list[StemInfo] = []
    for raw_path in raw_outputs:
        path = Path(raw_path)
        if not path.is_absolute():
            path = output_dir / path
        if not path.is_file():
            continue
        label = extract_stem_label(path.name)
        url = (
            f"/api/jobs/{job_id}/stems/{path.name}"
            if job_id
            else str(path.resolve())
        )
        stems.append(
            StemInfo(
                label=label,
                filename=path.name,
                size_bytes=path.stat().st_size,
                url=url,
            )
        )

    if not stems:
        raise RuntimeError("Separation completed without producing output stem files.")

    stems.sort(key=lambda s: (_STEM_ORDER.get(s.label, 99), s.filename.lower()))
    return stems, device_used


def run_job(
    job: JobRecord,
    source_path: Path,
    output_dir: Path,
    stage_callback: Callable[[str], None],
) -> tuple[list[StemInfo], str]:
    """JobManager runner adapter."""
    return separate_audio_file(
        source_path=source_path,
        output_dir=output_dir,
        preset_key=job.preset,
        output_format=job.output_format,
        device_mode=job.device_requested,
        job_id=job.job_id,
        stage_callback=stage_callback,
    )
