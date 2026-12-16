"""Central configuration, storage directories, curated models, and presets."""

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

_HF_OLD_BASE = "https://huggingface.co/lainlives/audio-separator-models-old/resolve/main"

MODEL_MIRRORS: dict[str, tuple[str, ...]] = {
    "UVR-MDX-NET-Inst_HQ_3.onnx": (
        f"{_HF_OLD_BASE}/UVR-MDX-NET-Inst_HQ_3.onnx",
        "https://huggingface.co/Politrees/UVR_resources/resolve/main/models/MDXNet/UVR-MDX-NET-Inst_HQ_3.onnx",
        "https://huggingface.co/seanghay/uvr_models/resolve/main/UVR-MDX-NET-Inst_HQ_3.onnx",
    ),
    "UVR-MDX-NET-Inst_HQ_4.onnx": (
        f"{_HF_OLD_BASE}/UVR-MDX-NET-Inst_HQ_4.onnx",
    ),
    "UVR_MDXNET_KARA_2.onnx": (
        f"{_HF_OLD_BASE}/UVR_MDXNET_KARA_2.onnx",
    ),
    "htdemucs.yaml": (f"{_HF_OLD_BASE}/htdemucs.yaml",),
    "955717e8-8726e21a.th": (f"{_HF_OLD_BASE}/955717e8-8726e21a.th",),
    "htdemucs_ft.yaml": (f"{_HF_OLD_BASE}/htdemucs_ft.yaml",),
    "f7e0c4bc-ba3fe64a.th": (f"{_HF_OLD_BASE}/f7e0c4bc-ba3fe64a.th",),
    "d12395a8-e57c48e6.th": (f"{_HF_OLD_BASE}/d12395a8-e57c48e6.th",),
    "92cfc3b6-ef3bcb9c.th": (f"{_HF_OLD_BASE}/92cfc3b6-ef3bcb9c.th",),
    "04573f0d-f3cf25b2.th": (f"{_HF_OLD_BASE}/04573f0d-f3cf25b2.th",),
    "htdemucs_6s.yaml": (f"{_HF_OLD_BASE}/htdemucs_6s.yaml",),
    "5c90dfd2-34c22ccb.th": (f"{_HF_OLD_BASE}/5c90dfd2-34c22ccb.th",),
    "model_mel_band_roformer_ep_3005_sdr_11.4360.ckpt": (
        f"{_HF_OLD_BASE}/model_mel_band_roformer_ep_3005_sdr_11.4360.ckpt",
    ),
    "model_mel_band_roformer_ep_3005_sdr_11.4360.yaml": (
        f"{_HF_OLD_BASE}/model_mel_band_roformer_ep_3005_sdr_11.4360.yaml",
    ),
    "model_bs_roformer_ep_317_sdr_12.9755.ckpt": (
        f"{_HF_OLD_BASE}/model_bs_roformer_ep_317_sdr_12.9755.ckpt",
    ),
    "model_bs_roformer_ep_317_sdr_12.9755.yaml": (
        f"{_HF_OLD_BASE}/model_bs_roformer_ep_317_sdr_12.9755.yaml",
    ),
}


@dataclass(frozen=True)
class ModelOption:
    """Selectable separation model entry exposed to UI, API, and CLI."""

    filename: str
    label: str
    preset_key: str
    architecture: str
    description: str
    speed_badge: str
    vram_badge: str
    size_mb: int
    recommended: bool
    required_files: tuple[str, ...]


@dataclass(frozen=True)
class SeparationPreset:
    """Configuration for a user-selectable stem separation preset."""

    key: str
    label: str
    description: str
    model_name: str
    required_files: tuple[str, ...]
    expected_stems: tuple[str, ...]


MODELS: dict[str, ModelOption] = {
    "UVR-MDX-NET-Inst_HQ_3.onnx": ModelOption(
        filename="UVR-MDX-NET-Inst_HQ_3.onnx",
        label="MDX-Net Inst HQ 3",
        preset_key="2stem",
        architecture="MDX-Net",
        description="Fast, crisp Vocals + Instrumental split; ideal for laptops and 2 GB GPUs.",
        speed_badge="Fast",
        vram_badge="Low VRAM",
        size_mb=64,
        recommended=True,
        required_files=("UVR-MDX-NET-Inst_HQ_3.onnx",),
    ),
    "UVR-MDX-NET-Inst_HQ_4.onnx": ModelOption(
        filename="UVR-MDX-NET-Inst_HQ_4.onnx",
        label="MDX-Net Inst HQ 4",
        preset_key="2stem",
        architecture="MDX-Net",
        description="Updated instrumental-focused MDX model with reduced vocal bleed.",
        speed_badge="Fast",
        vram_badge="Low VRAM",
        size_mb=64,
        recommended=False,
        required_files=("UVR-MDX-NET-Inst_HQ_4.onnx",),
    ),
    "UVR_MDXNET_KARA_2.onnx": ModelOption(
        filename="UVR_MDXNET_KARA_2.onnx",
        label="MDX-Net Karaoke 2",
        preset_key="2stem",
        architecture="MDX-Net",
        description="Lead-vocal extraction that keeps backing harmonies inside the instrumental.",
        speed_badge="Fast",
        vram_badge="Low VRAM",
        size_mb=64,
        recommended=False,
        required_files=("UVR_MDXNET_KARA_2.onnx",),
    ),
    "model_mel_band_roformer_ep_3005_sdr_11.4360.ckpt": ModelOption(
        filename="model_mel_band_roformer_ep_3005_sdr_11.4360.ckpt",
        label="Mel-Band RoFormer (Viperx 11.43)",
        preset_key="2stem",
        architecture="RoFormer",
        description="Ultra-clean vocal isolation using Mel-band transformer attention.",
        speed_badge="Slow",
        vram_badge="High VRAM",
        size_mb=870,
        recommended=False,
        required_files=(
            "model_mel_band_roformer_ep_3005_sdr_11.4360.ckpt",
            "model_mel_band_roformer_ep_3005_sdr_11.4360.yaml",
        ),
    ),
    "model_bs_roformer_ep_317_sdr_12.9755.ckpt": ModelOption(
        filename="model_bs_roformer_ep_317_sdr_12.9755.ckpt",
        label="BS-RoFormer (Viperx 12.97)",
        preset_key="2stem",
        architecture="RoFormer",
        description="Highest-fidelity 2-stem vocal/instrumental quality; auto-falls back to CPU on 2 GB VRAM.",
        speed_badge="Slow",
        vram_badge="High VRAM",
        size_mb=640,
        recommended=False,
        required_files=(
            "model_bs_roformer_ep_317_sdr_12.9755.ckpt",
            "model_bs_roformer_ep_317_sdr_12.9755.yaml",
        ),
    ),
    "htdemucs.yaml": ModelOption(
        filename="htdemucs.yaml",
        label="HTDemucs v4 (Balanced)",
        preset_key="4stem",
        architecture="Demucs v4",
        description="Meta Hybrid Transformer splitting Vocals, Drums, Bass, and Other.",
        speed_badge="Balanced",
        vram_badge="Low VRAM",
        size_mb=84,
        recommended=True,
        required_files=("htdemucs.yaml", "955717e8-8726e21a.th"),
    ),
    "htdemucs_ft.yaml": ModelOption(
        filename="htdemucs_ft.yaml",
        label="HTDemucs Fine-Tuned (4x Bag)",
        preset_key="4stem",
        architecture="Demucs v4",
        description="Four fine-tuned Demucs models combined for cleaner 4-stem separation (~4x slower).",
        speed_badge="Slow",
        vram_badge="Low VRAM",
        size_mb=336,
        recommended=False,
        required_files=(
            "htdemucs_ft.yaml",
            "f7e0c4bc-ba3fe64a.th",
            "d12395a8-e57c48e6.th",
            "92cfc3b6-ef3bcb9c.th",
            "04573f0d-f3cf25b2.th",
        ),
    ),
    "htdemucs_6s.yaml": ModelOption(
        filename="htdemucs_6s.yaml",
        label="HTDemucs 6-Stem",
        preset_key="6stem",
        architecture="Demucs v4",
        description="Full 6-stem band split adding isolated Guitar and Piano tracks.",
        speed_badge="Balanced",
        vram_badge="Low VRAM",
        size_mb=84,
        recommended=True,
        required_files=("htdemucs_6s.yaml", "5c90dfd2-34c22ccb.th"),
    ),
}


PRESETS: dict[str, SeparationPreset] = {
    "2stem": SeparationPreset(
        key="2stem",
        label="2 Stems (Vocals + Instrumental)",
        description="Vocals vs. full backing track",
        model_name="UVR-MDX-NET-Inst_HQ_3.onnx",
        required_files=MODELS["UVR-MDX-NET-Inst_HQ_3.onnx"].required_files,
        expected_stems=("Vocals", "Instrumental"),
    ),
    "4stem": SeparationPreset(
        key="4stem",
        label="4 Stems (Vocals, Drums, Bass, Other)",
        description="Multi-instrument rhythm & melody split",
        model_name="htdemucs.yaml",
        required_files=MODELS["htdemucs.yaml"].required_files,
        expected_stems=("Vocals", "Drums", "Bass", "Other"),
    ),
    "6stem": SeparationPreset(
        key="6stem",
        label="6 Stems (+ Guitar & Piano)",
        description="Full band decomposition",
        model_name="htdemucs_6s.yaml",
        required_files=MODELS["htdemucs_6s.yaml"].required_files,
        expected_stems=("Vocals", "Drums", "Bass", "Guitar", "Piano", "Other"),
    ),
}


def resolve_model_choice(preset_key: str, model_name: str | None = None) -> ModelOption:
    """Validate preset and optional model override, returning the resolved ModelOption."""
    if preset_key not in PRESETS:
        raise ValueError(f"Unknown preset '{preset_key}'. Expected one of: {', '.join(PRESETS)}")
    chosen = (model_name or "").strip() or PRESETS[preset_key].model_name
    option = MODELS.get(chosen)
    if option is None:
        raise ValueError(f"Unsupported model '{chosen}'.")
    if option.preset_key != preset_key:
        raise ValueError(
            f"Model '{chosen}' belongs to preset '{option.preset_key}', not '{preset_key}'."
        )
    return option
