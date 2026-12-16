"""Local audio source separation service built on audio-separator and PyTorch/ONNX."""

from __future__ import annotations

import contextlib
import gc
import hashlib
import importlib.resources
import inspect
import json
import os
import re
import threading
import time
from pathlib import Path
from typing import Callable, Iterator

from app.config import (
    LOW_VRAM_THRESHOLD_MB,
    MODELS,
    MODELS_DIR,
    MODEL_MIRRORS,
    ModelOption,
    PRESETS,
    SeparationPreset,
    resolve_model_choice,
)
from app.ffmpeg_utils import ensure_ffmpeg_on_path, probe_audio_duration
from app.jobs import JobCancelledError, JobRecord, ProgressCallback, StemInfo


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


def is_model_cached(model_option: ModelOption) -> bool:
    """Return True if all required model files already exist locally on disk."""
    return all((MODELS_DIR / filename).is_file() for filename in model_option.required_files)


def _check_cancelled(cancel_event: threading.Event | None) -> None:
    if cancel_event is not None and cancel_event.is_set():
        raise JobCancelledError("Separation cancelled by user.")


def ensure_preset_models_downloaded(
    model_or_preset: ModelOption | SeparationPreset,
    progress_callback: ProgressCallback | None = None,
    cancel_event: threading.Event | None = None,
) -> None:
    """Download missing preset models from fast HuggingFace mirrors with SHA-256 checks."""
    import requests

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    for stale in MODELS_DIR.glob("*.partial"):
        stale.unlink(missing_ok=True)

    checksums = _load_expected_checksums()

    for filename in model_or_preset.required_files:
        _check_cancelled(cancel_event)
        target = MODELS_DIR / filename
        expected = checksums.get(filename)
        if target.is_file() and _sha256_matches(target, expected):
            continue
        if target.is_file():
            target.unlink(missing_ok=True)

        mirrors = MODEL_MIRRORS.get(filename, ())
        for url in mirrors:
            _check_cancelled(cancel_event)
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
                            _check_cancelled(cancel_event)
                            if not chunk:
                                continue
                            fp.write(chunk)
                            downloaded += len(chunk)
                            now = time.perf_counter()
                            if progress_callback and (now - last_notify >= 0.5 or (total and downloaded >= total)):
                                last_notify = now
                                speed_mb = downloaded / max(now - started, 0.01) / (1024 * 1024)
                                done_mb = downloaded / (1024 * 1024)
                                if total > 0:
                                    pct = min(100, int(downloaded * 100 / total))
                                    total_mb = total / (1024 * 1024)
                                    progress_callback(
                                        f"Downloading {filename} ({done_mb:.1f}/{total_mb:.1f} MB @ {speed_mb:.2f} MB/s)",
                                        pct,
                                        0.0,
                                    )
                                else:
                                    progress_callback(
                                        f"Downloading {filename} ({done_mb:.1f} MB @ {speed_mb:.2f} MB/s)",
                                        None,
                                        0.0,
                                    )

                if not _sha256_matches(partial, expected):
                    partial.unlink(missing_ok=True)
                    continue
                os.replace(partial, target)
                break
            except JobCancelledError:
                partial.unlink(missing_ok=True)
                raise
            except Exception:  # noqa: BLE001
                partial.unlink(missing_ok=True)
                continue


def _build_separator(
    *,
    model_option: ModelOption,
    output_dir: Path,
    output_format: str,
    use_gpu: bool,
    low_vram: bool,
    progress_callback: ProgressCallback | None = None,
    cancel_event: threading.Event | None = None,
):
    from audio_separator.separator import Separator

    ensure_preset_models_downloaded(
        model_option,
        progress_callback=progress_callback,
        cancel_event=cancel_event,
    )
    _check_cancelled(cancel_event)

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
    mdxc_params = {
        "segment_size": 256,
        "override_model_segment_size": False,
        "batch_size": 1 if (use_gpu and low_vram) else None,
        "overlap": 2 if (use_gpu and low_vram) else None,
        "pitch_shift": 0,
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
        mdxc_params=mdxc_params,
    )

    if not use_gpu:
        separator.torch_device = separator.torch_device_cpu
        separator.onnx_execution_provider = ["CPUExecutionProvider"]

    separator.load_model(model_filename=model_option.filename)
    return separator


class UnifiedAudioProgress:
    """Computes unified monotonic percentage and audio-seconds covered across chunks."""

    def __init__(
        self,
        *,
        total_seconds: float | None,
        device_tag: str,
        preset_label: str,
        notify: ProgressCallback,
    ) -> None:
        self.total_seconds = float(total_seconds) if total_seconds and total_seconds > 0 else None
        self.device_tag = device_tag
        self.preset_label = preset_label
        self.notify = notify
        self.chunk_durations: list[float] = [self.total_seconds] if self.total_seconds else [1.0]
        self.chunk_index = 0
        self.is_chunked = False
        self.max_covered = 0.0
        self.suppress_tqdm = False
        self._last_emit = 0.0

    def set_chunks(self, chunk_duration_seconds: float, num_chunks: int) -> None:
        self.is_chunked = True
        self.chunk_index = 0
        if self.total_seconds and chunk_duration_seconds > 0 and num_chunks > 0:
            self.chunk_durations = [
                max(0.1, min(chunk_duration_seconds, self.total_seconds - i * chunk_duration_seconds))
                for i in range(num_chunks)
            ]
        else:
            self.chunk_durations = [1.0] * max(1, num_chunks)
        self.notify(
            f"Separating stems on {self.device_tag} ({self.preset_label})",
            1,
            0.0,
        )

    def update_tqdm(self, done: int, total: int, force: bool = False) -> None:
        if self.suppress_tqdm or total <= 0:
            return
        now = time.perf_counter()
        if not force and now - self._last_emit < 0.5 and done < total:
            return
        self._last_emit = now

        frac = min(1.0, max(0.0, done / total))
        idx = min(self.chunk_index, len(self.chunk_durations) - 1)

        if self.total_seconds:
            base = sum(self.chunk_durations[:idx])
            covered = min(self.total_seconds, base + frac * self.chunk_durations[idx])
            self.max_covered = max(self.max_covered, covered)
            pct = min(98, max(1, int(round(self.max_covered * 100 / self.total_seconds))))
            self.notify(
                f"Separating stems on {self.device_tag} ({self.preset_label})",
                pct,
                round(self.max_covered, 1),
            )
        else:
            pct = min(98, max(1, int(round(((idx + frac) / max(1, len(self.chunk_durations))) * 100))))
            self.notify(
                f"Separating stems on {self.device_tag} ({self.preset_label})",
                pct,
                None,
            )

    def advance_chunk(self) -> None:
        if self.total_seconds and self.chunk_index < len(self.chunk_durations):
            self.max_covered = max(
                self.max_covered,
                min(self.total_seconds, sum(self.chunk_durations[: self.chunk_index + 1])),
            )
        self.chunk_index += 1

    def on_merging(self) -> None:
        if self.total_seconds:
            self.max_covered = self.total_seconds
            self.notify("Merging & saving stems", 99, round(self.total_seconds, 1))
        else:
            self.notify("Merging & saving stems", 99, None)


def _probe_duration_fallback(source_path: Path) -> float | None:
    duration = probe_audio_duration(source_path)
    if duration is not None:
        return duration
    try:
        import soundfile as sf

        return round(float(sf.info(str(source_path)).duration), 2)
    except Exception:  # noqa: BLE001
        return None


@contextlib.contextmanager
def _track_inference_progress(
    separator,
    tracker: UnifiedAudioProgress,
    cancel_event: threading.Event | None = None,
) -> Iterator[None]:
    """Track chunked and single-pass separation into unified seconds + percentage."""
    patched_modules: list[tuple[object, str, object]] = []

    def wrap_tqdm_module(mod: object) -> None:
        if not hasattr(mod, "tqdm"):
            return
        orig_tqdm = getattr(mod, "tqdm")

        class ProgressTqdm(orig_tqdm):
            def update(self, n: int = 1):
                _check_cancelled(cancel_event)
                res = super().update(n)
                if self.total:
                    tracker.update_tqdm(self.n, self.total, force=(self.n >= self.total))
                return res

        patched_modules.append((mod, "tqdm", orig_tqdm))
        setattr(mod, "tqdm", ProgressTqdm)

    for mod_name in (
        "audio_separator.separator.architectures.mdx_separator",
        "audio_separator.separator.architectures.mdxc_separator",
        "audio_separator.separator.uvr_lib_v5.demucs.apply",
        "audio_separator.separator.uvr_lib_v5.demucs.utils",
    ):
        try:
            mod = __import__(mod_name, fromlist=["tqdm"])
            wrap_tqdm_module(mod)
        except Exception:  # noqa: BLE001
            continue

    try:
        import audio_separator.separator.audio_chunking as chunk_mod

        orig_split = chunk_mod.AudioChunker.split_audio
        orig_merge = chunk_mod.AudioChunker.merge_chunks

        def tracked_split(self_chunker, input_path, output_dir):
            _check_cancelled(cancel_event)
            paths = orig_split(self_chunker, input_path, output_dir)
            tracker.set_chunks(self_chunker.chunk_duration_ms / 1000.0, len(paths))
            return paths

        def tracked_merge(self_chunker, chunk_paths, output_path):
            _check_cancelled(cancel_event)
            tracker.on_merging()
            return orig_merge(self_chunker, chunk_paths, output_path)

        patched_modules.append((chunk_mod.AudioChunker, "split_audio", orig_split))
        patched_modules.append((chunk_mod.AudioChunker, "merge_chunks", orig_merge))
        chunk_mod.AudioChunker.split_audio = tracked_split
        chunk_mod.AudioChunker.merge_chunks = tracked_merge
    except Exception:  # noqa: BLE001
        pass

    model_instance = getattr(separator, "model_instance", None)
    if (
        model_instance is not None
        and hasattr(model_instance, "demix")
        and "is_match_mix" in inspect.signature(model_instance.demix).parameters
    ):
        orig_demix = model_instance.demix

        def tracked_demix(mix, is_match_mix=False):
            prev = tracker.suppress_tqdm
            tracker.suppress_tqdm = bool(is_match_mix)
            try:
                return orig_demix(mix, is_match_mix=is_match_mix)
            finally:
                tracker.suppress_tqdm = prev

        patched_modules.append((model_instance, "demix", orig_demix))
        model_instance.demix = tracked_demix

    if hasattr(separator, "_separate_file"):
        orig_separate_file = separator._separate_file

        def tracked_separate_file(audio_file_path, custom_output_names=None, return_numpy=False):
            _check_cancelled(cancel_event)
            try:
                return orig_separate_file(audio_file_path, custom_output_names, return_numpy=return_numpy)
            finally:
                if tracker.is_chunked:
                    tracker.advance_chunk()

        patched_modules.append((separator, "_separate_file", orig_separate_file))
        separator._separate_file = tracked_separate_file

    try:
        yield
    finally:
        for target, attr, orig in reversed(patched_modules):
            setattr(target, attr, orig)


def _run_separation_pass(
    *,
    preset: SeparationPreset,
    model_option: ModelOption,
    source_path: Path,
    output_dir: Path,
    output_format: str,
    use_gpu: bool,
    low_vram: bool,
    device_tag: str,
    total_seconds: float | None,
    notify: ProgressCallback,
    cancel_event: threading.Event | None = None,
) -> list[str]:
    _check_cancelled(cancel_event)
    notify(f"Preparing {model_option.label} on {device_tag}", 0, 0.0)
    separator = _build_separator(
        model_option=model_option,
        output_dir=output_dir,
        output_format=output_format,
        use_gpu=use_gpu,
        low_vram=low_vram,
        progress_callback=notify,
        cancel_event=cancel_event,
    )
    _check_cancelled(cancel_event)
    tracker = UnifiedAudioProgress(
        total_seconds=total_seconds,
        device_tag=device_tag,
        preset_label=f"{preset.label} · {model_option.label}",
        notify=notify,
    )
    notify(f"Separating stems on {device_tag} ({model_option.label})", 0, 0.0)
    with _track_inference_progress(separator, tracker, cancel_event=cancel_event):
        return separator.separate(str(source_path))


def separate_audio_file(
    *,
    source_path: Path,
    output_dir: Path,
    preset_key: str,
    model_name: str | None = None,
    output_format: str = "wav",
    device_mode: str = "auto",
    job_id: str | None = None,
    duration_seconds: float | None = None,
    stage_callback: Callable[[str], None] | None = None,
    progress_callback: ProgressCallback | None = None,
    cancel_event: threading.Event | None = None,
) -> tuple[list[StemInfo], str]:
    """Run local stem separation and return ordered StemInfo entries + device label."""
    _check_cancelled(cancel_event)
    model_option = resolve_model_choice(preset_key, model_name)
    preset = PRESETS[preset_key]
    hw = detect_hardware()
    if not hw["ffmpeg"]["available"]:
        raise RuntimeError("FFmpeg was not found on PATH or in static-ffmpeg.")

    cuda_available = bool(hw["gpu"]["cuda_available"])
    low_vram = bool(hw["gpu"]["low_vram_mode"])

    if device_mode == "gpu" and not cuda_available:
        raise RuntimeError("GPU mode requested, but CUDA is not available on this machine.")

    try_gpu = cuda_available and device_mode in ("auto", "gpu")
    total_seconds = duration_seconds if duration_seconds is not None else _probe_duration_fallback(source_path)

    def notify(msg: str, pct: int | None = None, covered: float | None = None) -> None:
        if progress_callback:
            progress_callback(msg, pct, covered)
        elif stage_callback:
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
                model_option=model_option,
                source_path=source_path,
                output_dir=output_dir,
                output_format=output_format,
                use_gpu=True,
                low_vram=low_vram,
                device_tag="GPU",
                total_seconds=total_seconds,
                notify=notify,
                cancel_event=cancel_event,
            )
            device_used = gpu_label
        except JobCancelledError:
            raise
        except Exception as exc:  # noqa: BLE001
            _clear_cuda_cache()
            _check_cancelled(cancel_event)
            if device_mode == "gpu" or not _is_gpu_memory_error(exc):
                raise
            for leftover in output_dir.glob(f"*.{output_format.lower()}"):
                leftover.unlink(missing_ok=True)
            notify("GPU memory/runtime limit hit; retrying cleanly on CPU", 0, 0.0)
            raw_outputs = _run_separation_pass(
                preset=preset,
                model_option=model_option,
                source_path=source_path,
                output_dir=output_dir,
                output_format=output_format,
                use_gpu=False,
                low_vram=False,
                device_tag="CPU",
                total_seconds=total_seconds,
                notify=notify,
                cancel_event=cancel_event,
            )
            device_used = "cpu (auto-fallback)"
        finally:
            _clear_cuda_cache()
    else:
        raw_outputs = _run_separation_pass(
            preset=preset,
            model_option=model_option,
            source_path=source_path,
            output_dir=output_dir,
            output_format=output_format,
            use_gpu=False,
            low_vram=False,
            device_tag="CPU",
            total_seconds=total_seconds,
            notify=notify,
            cancel_event=cancel_event,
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
    progress_callback: ProgressCallback,
    cancel_event: threading.Event | None = None,
) -> tuple[list[StemInfo], str]:
    """JobManager runner adapter."""
    return separate_audio_file(
        source_path=source_path,
        output_dir=output_dir,
        preset_key=job.preset,
        model_name=job.model_name or None,
        output_format=job.output_format,
        device_mode=job.device_requested,
        job_id=job.job_id,
        duration_seconds=job.duration_seconds,
        progress_callback=progress_callback,
        cancel_event=cancel_event,
    )
