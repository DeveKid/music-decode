"""Tests for separator service helpers, hardware detection, and CPU fallback."""

from __future__ import annotations

from pathlib import Path

from app.separator_service import (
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
