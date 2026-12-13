"""FFmpeg discovery and lightweight audio metadata utilities."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class FFmpegStatus:
    """Resolved paths and availability of FFmpeg binaries."""

    available: bool
    ffmpeg_path: str | None
    ffprobe_path: str | None


def _candidate_bin_dirs() -> list[Path]:
    """Return likely Windows locations where WinGet/Chocolatey place FFmpeg."""
    candidates: list[Path] = []
    local_app_data = os.environ.get("LOCALAPPDATA")
    if local_app_data:
        winget_root = Path(local_app_data) / "Microsoft" / "WinGet"
        candidates.append(winget_root / "Links")
        packages_dir = winget_root / "Packages"
        if packages_dir.is_dir():
            for pkg in packages_dir.glob("*FFmpeg*"):
                for exe in pkg.rglob("ffmpeg.exe"):
                    candidates.append(exe.parent)
    program_data = os.environ.get("ProgramData")
    if program_data:
        candidates.append(Path(program_data) / "chocolatey" / "bin")
    candidates.append(Path("C:/ffmpeg/bin"))
    return candidates


def ensure_ffmpeg_on_path() -> FFmpegStatus:
    """Locate ffmpeg/ffprobe on PATH or common install locations and update PATH."""
    ffmpeg = shutil.which("ffmpeg")
    ffprobe = shutil.which("ffprobe")

    if not ffmpeg or not ffprobe:
        try:
            import static_ffmpeg  # type: ignore[import-not-found]

            static_ffmpeg.add_paths(weak=True)
        except Exception:  # noqa: BLE001
            pass
        ffmpeg = shutil.which("ffmpeg")
        ffprobe = shutil.which("ffprobe")

    if not ffmpeg or not ffprobe:
        current_path = os.environ.get("PATH", "")
        path_parts = current_path.split(os.pathsep) if current_path else []
        for candidate_dir in _candidate_bin_dirs():
            ffmpeg_exe = candidate_dir / ("ffmpeg.exe" if os.name == "nt" else "ffmpeg")
            if ffmpeg_exe.is_file():
                dir_str = str(candidate_dir)
                if dir_str not in path_parts:
                    path_parts.insert(0, dir_str)
                    os.environ["PATH"] = os.pathsep.join(path_parts)
                break
        ffmpeg = shutil.which("ffmpeg")
        ffprobe = shutil.which("ffprobe")

    return FFmpegStatus(
        available=bool(ffmpeg),
        ffmpeg_path=ffmpeg,
        ffprobe_path=ffprobe,
    )


def probe_audio_duration(file_path: Path) -> float | None:
    """Return audio duration in seconds using ffprobe when available."""
    status = ensure_ffmpeg_on_path()
    if not status.ffprobe_path:
        return None
    try:
        result = subprocess.run(
            [
                status.ffprobe_path,
                "-v",
                "quiet",
                "-print_format",
                "json",
                "-show_format",
                str(file_path),
            ],
            capture_output=True,
            text=True,
            timeout=15,
            check=True,
        )
        data = json.loads(result.stdout or "{}")
        duration_str = data.get("format", {}).get("duration")
        return round(float(duration_str), 2) if duration_str is not None else None
    except (subprocess.SubprocessError, ValueError, OSError):
        return None
