"""Central configuration, storage directories, and separation model presets."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parent.parent
UPLOADS_DIR = ROOT_DIR / "uploads"
OUTPUTS_DIR = ROOT_DIR / "outputs"
MODELS_DIR = ROOT_DIR / "models"
STATIC_DIR = ROOT_DIR / "static"

LOW_VRAM_THRESHOLD_MB = 3072

ALLOWED_INPUT_EXTENSIONS = {
    ".mp3",
    ".wav",
    ".flac",
    ".m4a",
    ".ogg",
    ".aac",
    ".opus",
    ".wma",
}

OUTPUT_FORMATS = ("wav", "mp3", "flac")
DEVICE_MODES = ("auto", "gpu", "cpu")


MODEL_MIRRORS: dict[str, tuple[str, ...]] = {
    "UVR-MDX-NET-Inst_HQ_3.onnx": (
        "https://huggingface.co/lainlives/audio-separator-models-old/resolve/main/UVR-MDX-NET-Inst_HQ_3.onnx",
        "https://huggingface.co/Politrees/UVR_resources/resolve/main/models/MDXNet/UVR-MDX-NET-Inst_HQ_3.onnx",
        "https://huggingface.co/seanghay/uvr_models/resolve/main/UVR-MDX-NET-Inst_HQ_3.onnx",
    ),
    "htdemucs.yaml": (
        "https://huggingface.co/lainlives/audio-separator-models-old/resolve/main/htdemucs.yaml",
    ),
    "955717e8-8726e21a.th": (
        "https://huggingface.co/lainlives/audio-separator-models-old/resolve/main/955717e8-8726e21a.th",
    ),
    "htdemucs_6s.yaml": (
        "https://huggingface.co/lainlives/audio-separator-models-old/resolve/main/htdemucs_6s.yaml",
    ),
    "5c90dfd2-34c22ccb.th": (
        "https://huggingface.co/lainlives/audio-separator-models-old/resolve/main/5c90dfd2-34c22ccb.th",
    ),
}


@dataclass(frozen=True)
class SeparationPreset:
    """Configuration for a user-selectable stem separation preset."""

    key: str
    label: str
    description: str
    model_name: str
    required_files: tuple[str, ...]
    expected_stems: tuple[str, ...]


PRESETS: dict[str, SeparationPreset] = {
    "2stem": SeparationPreset(
        key="2stem",
        label="2 Stems (Vocals + Instrumental)",
        description="Fastest & lightest — MDX-Net ONNX",
        model_name="UVR-MDX-NET-Inst_HQ_3.onnx",
        required_files=("UVR-MDX-NET-Inst_HQ_3.onnx",),
        expected_stems=("Vocals", "Instrumental"),
    ),
    "4stem": SeparationPreset(
        key="4stem",
        label="4 Stems (Vocals, Drums, Bass, Other)",
        description="Multi-instrument split — HTDemucs",
        model_name="htdemucs.yaml",
        required_files=("htdemucs.yaml", "955717e8-8726e21a.th"),
        expected_stems=("Vocals", "Drums", "Bass", "Other"),
    ),
    "6stem": SeparationPreset(
        key="6stem",
        label="6 Stems (+ Guitar & Piano)",
        description="Full band split — HTDemucs 6s",
        model_name="htdemucs_6s.yaml",
        required_files=("htdemucs_6s.yaml", "5c90dfd2-34c22ccb.th"),
        expected_stems=("Vocals", "Drums", "Bass", "Guitar", "Piano", "Other"),
    ),
}
