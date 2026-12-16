"""Tests for separator service helpers, hardware detection, and CPU fallback."""

from __future__ import annotations

from pathlib import Path

import threading

import pytest

from app.config import resolve_model_choice
from app.jobs import JobCancelledError
from app.separator_service import (
    UnifiedAudioProgress,
    _is_gpu_memory_error,
    detect_hardware,
    extract_stem_label,
    separate_audio_file,
)


def test_extract_stem_label_parses_standard_names() -> None:
    assert extract_stem_label("song_(Vocals)_UVR-MDX-NET-Inst_HQ_3.wav") == "Vocals"
    assert extract_stem_label("song_(Instrumental)_UVR-MDX-NET-Inst_HQ_3.wav") == "Instrumental"
    assert extract_stem_label("song_(drums)_htdemucs.flac") == "Drums"
    assert extract_stem_label("song_(Guitar)_htdemucs_6s.mp3") == "Guitar"


def test_gpu_memory_error_matcher() -> None:
    assert _is_gpu_memory_error(RuntimeError("CUDA out of memory. Tried to allocate 512 MiB"))
    assert _is_gpu_memory_error(RuntimeError("Failed to load cublasLt64_13.dll"))
    assert not _is_gpu_memory_error(ValueError("Invalid sample rate"))


def test_detect_hardware_structure() -> None:
    hw = detect_hardware()
    assert hw["cpu_cores"] >= 1
    assert "cuda_available" in hw["gpu"]
    assert hw["ffmpeg"]["available"] is True


def test_separate_auto_falls_back_to_cpu_on_gpu_oom(tmp_path: Path, monkeypatch) -> None:
    src = tmp_path / "song.wav"
    src.write_bytes(b"RIFFdemo")
    out_dir = tmp_path / "out"
    out_dir.mkdir()

    monkeypatch.setattr(
        "app.separator_service.detect_hardware",
        lambda: {
            "cpu_cores": 8,
            "gpu": {
                "cuda_available": True,
                "name": "Test GPU",
                "vram_mb": 2048,
                "low_vram_mode": True,
            },
            "onnx_cuda_available": True,
            "ffmpeg": {"available": True, "ffmpeg_path": "ffmpeg", "ffprobe_path": "ffprobe"},
        },
    )

    calls: list[bool] = []

    class FakeSeparator:
        def __init__(self, use_gpu: bool) -> None:
            self.use_gpu = use_gpu

        def separate(self, _path: str) -> list[str]:
            if self.use_gpu:
                raise RuntimeError("CUDA out of memory")
            v = out_dir / "song_(Vocals).wav"
            i = out_dir / "song_(Instrumental).wav"
            v.write_bytes(b"vocals")
            i.write_bytes(b"inst")
            return [str(v), str(i)]

    def fake_build_separator(*, use_gpu: bool, **_kwargs):
        calls.append(use_gpu)
        return FakeSeparator(use_gpu=use_gpu)

    monkeypatch.setattr("app.separator_service._build_separator", fake_build_separator)

    stems, device_used = separate_audio_file(
        source_path=src,
        output_dir=out_dir,
        preset_key="2stem",
        output_format="wav",
        device_mode="auto",
        job_id="abc123",
    )

    assert calls == [True, False]
    assert device_used == "cpu (auto-fallback)"
    assert [s.label for s in stems] == ["Vocals", "Instrumental"]


def test_unified_audio_progress_tracks_seconds_monotonically_across_chunks() -> None:
    events: list[tuple[str, int | None, float | None]] = []
    tracker = UnifiedAudioProgress(
        total_seconds=450.0,
        device_tag="GPU",
        preset_label="2 Stems",
        notify=lambda msg, pct, cov: events.append((msg, pct, cov)),
    )

    # Simulate 3 chunks: 180s, 180s, 90s
    tracker.set_chunks(180.0, 3)
    assert tracker.chunk_durations == [180.0, 180.0, 90.0]

    # Halfway through chunk 1 -> 90s / 450s = 20%
    tracker.update_tqdm(50, 100, force=True)
    assert events[-1][1:] == (20, 90.0)

    # Suppress match_mix pass so progress does not reset or move backward
    tracker.suppress_tqdm = True
    tracker.update_tqdm(1, 100, force=True)
    assert events[-1][1:] == (20, 90.0)
    tracker.suppress_tqdm = False

    # Complete chunk 1, move halfway through chunk 2 -> 180 + 90 = 270s / 450s = 60%
    tracker.advance_chunk()
    tracker.update_tqdm(50, 100, force=True)
    assert events[-1][1:] == (60, 270.0)

    # Complete chunk 2, finish chunk 3 -> 450s / 450s (capped at 98% until merge)
    tracker.advance_chunk()
    tracker.update_tqdm(100, 100, force=True)
    assert events[-1][1:] == (98, 450.0)

    tracker.on_merging()
    assert events[-1][1:] == (99, 450.0)


def test_resolve_model_choice_defaults_and_validation() -> None:
    default_2 = resolve_model_choice("2stem")
    assert default_2.filename == "UVR-MDX-NET-Inst_HQ_3.onnx"

    roformer = resolve_model_choice("2stem", "model_bs_roformer_ep_317_sdr_12.9755.ckpt")
    assert roformer.architecture == "RoFormer"

    with pytest.raises(ValueError):
        resolve_model_choice("4stem", "UVR-MDX-NET-Inst_HQ_3.onnx")

    with pytest.raises(ValueError):
        resolve_model_choice("2stem", "nonexistent-model.onnx")


def test_separate_audio_file_aborts_immediately_when_cancelled(tmp_path: Path, monkeypatch) -> None:
    src = tmp_path / "song.wav"
    src.write_bytes(b"RIFFdemo")
    out_dir = tmp_path / "out"
    out_dir.mkdir()

    cancel_event = threading.Event()
    cancel_event.set()

    with pytest.raises(JobCancelledError):
        separate_audio_file(
            source_path=src,
            output_dir=out_dir,
            preset_key="2stem",
            cancel_event=cancel_event,
        )
