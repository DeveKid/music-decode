"""Tests for FFmpeg detection and audio probing."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import soundfile as sf

from app.ffmpeg_utils import ensure_ffmpeg_on_path, probe_audio_duration


def test_ffmpeg_detected_and_probes_wav_duration(tmp_path: Path) -> None:
    status = ensure_ffmpeg_on_path()
    assert status.available is True
    assert status.ffmpeg_path is not None

    sample_rate = 44100
    duration_sec = 1.5
    t = np.linspace(0, duration_sec, int(sample_rate * duration_sec), endpoint=False)
    stereo = np.column_stack([0.2 * np.sin(2 * np.pi * 440 * t), 0.2 * np.sin(2 * np.pi * 440 * t)])
    wav_path = tmp_path / "tone.wav"
    sf.write(wav_path, stereo, sample_rate)

    probed = probe_audio_duration(wav_path)
    assert probed is not None
    assert abs(probed - duration_sec) < 0.1
