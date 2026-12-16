"""Local CLI tool for separating vocals and instruments from an audio file."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from app.config import DEVICE_MODES, MODELS, OUTPUTS_DIR, OUTPUT_FORMATS, PRESETS
from app.ffmpeg_utils import probe_audio_duration
from app.separator_service import detect_hardware, separate_audio_file


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Separate vocals and instruments locally from an audio file."
    )
    parser.add_argument(
        "input_file",
        nargs="?",
        type=Path,
        help="Path to input audio file (mp3, wav, flac, etc.)",
    )
    parser.add_argument(
        "--mode",
        choices=list(PRESETS.keys()),
        default="2stem",
        help="2stem (Vocals+Instrumental), 4stem (Vocals, Drums, Bass, Other), or 6stem (+Guitar, Piano)",
    )
    parser.add_argument(
        "--model",
        default=None,
        help="Optional model filename from --list-models (defaults to preset recommended model)",
    )
    parser.add_argument(
        "--list-models",
        action="store_true",
        help="List all curated models with speed/VRAM hints and exit",
    )
    parser.add_argument(
        "--format",
        dest="output_format",
        choices=list(OUTPUT_FORMATS),
        default="wav",
        help="Output audio format (default: wav)",
    )
    parser.add_argument(
        "--device",
        choices=list(DEVICE_MODES),
        default="auto",
        help="Compute device: auto (smart GPU/CPU fallback), gpu, or cpu",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Output directory (defaults to outputs/cli_<trackname>)",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)

    if args.list_models:
        print("Curated Separation Models:")
        for m in MODELS.values():
            rec = " [recommended]" if m.recommended else ""
            print(
                f"  - {m.filename} ({m.preset_key}, {m.architecture}, {m.speed_badge}, {m.vram_badge}, ~{m.size_mb} MB){rec}"
            )
            print(f"      {m.description}")
        return 0

    if args.input_file is None:
        print("Error: input_file is required unless --list-models is passed.", file=sys.stderr)
        return 2

    input_path: Path = args.input_file.resolve()
    if not input_path.is_file():
        print(f"Error: Input file not found: {input_path}", file=sys.stderr)
        return 1

    hw = detect_hardware()
    gpu = hw["gpu"]
    print(
        f"Hardware: GPU={gpu['name']} ({gpu['vram_mb']} MB VRAM)"
        if gpu["cuda_available"]
        else f"Hardware: CPU ({hw['cpu_cores']} threads)"
    )

    def format_duration(sec: float) -> str:
        total = max(0, int(sec))
        return f"{total // 60}:{total % 60:02d}"

    total_duration = probe_audio_duration(input_path)

    def print_progress(msg: str, pct: int | None, covered: float | None) -> None:
        if pct is not None and covered is not None and total_duration:
            print(
                f"[{pct:3d}%] {covered:.1f}s / {total_duration:.1f}s "
                f"({format_duration(covered)} / {format_duration(total_duration)}) - {msg}"
            )
        elif pct is not None:
            print(f"[{pct:3d}%] {msg}")
        else:
            print(f"[status] {msg}")

    out_dir = (args.out_dir or (OUTPUTS_DIR / f"cli_{input_path.stem}")).resolve()
    stems, device_used = separate_audio_file(
        source_path=input_path,
        output_dir=out_dir,
        preset_key=args.mode,
        model_name=args.model,
        output_format=args.output_format,
        device_mode=args.device,
        duration_seconds=total_duration,
        progress_callback=print_progress,
    )

    print(f"\nDone using {device_used}. Output directory: {out_dir}")
    for stem in stems:
        size_mb = stem.size_bytes / (1024 * 1024)
        print(f"  - {stem.label}: {stem.filename} ({size_mb:.2f} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
