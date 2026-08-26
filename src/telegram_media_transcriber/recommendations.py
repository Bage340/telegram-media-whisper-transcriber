from __future__ import annotations

from dataclasses import dataclass

from telegram_media_transcriber.domain import DeviceChoice, HardwareInfo, ModelChoice


@dataclass(frozen=True, slots=True)
class Recommendation:
    model: ModelChoice
    device: DeviceChoice
    compute_type: str
    summary: str


MODEL_GUIDANCE = {
    ModelChoice.SMALL: {
        "speed": "Fast",
        "accuracy": "Good",
        "memory": "Lowest of the included models",
        "description": "Best for weaker computers or large batches of clear recordings.",
    },
    ModelChoice.MEDIUM: {
        "speed": "Balanced",
        "accuracy": "Very good",
        "memory": "Moderate",
        "description": "Recommended for most users as a speed and quality compromise.",
    },
    ModelChoice.LARGE_V3: {
        "speed": "Slowest",
        "accuracy": "Highest",
        "memory": "Highest",
        "description": "Best when quality matters most and a powerful NVIDIA GPU is available.",
    },
}


def recommend_configuration(hardware: HardwareInfo) -> Recommendation:
    if hardware.cuda_available:
        vram = hardware.vram_gb or 0
        if vram >= 8:
            model = ModelChoice.LARGE_V3
        elif vram >= 4:
            model = ModelChoice.MEDIUM
        else:
            model = ModelChoice.SMALL
        gpu = hardware.gpu_name or "the detected CUDA GPU"
        return Recommendation(
            model,
            DeviceChoice.CUDA,
            "float16",
            f"Recommended: {model.value} + GPU FP16. This should suit {gpu}; actual memory use and speed depend on the media and backend version.",
        )
    ram = hardware.ram_gb or 0
    model = ModelChoice.MEDIUM if ram >= 16 else ModelChoice.SMALL
    return Recommendation(
        model,
        DeviceChoice.CPU,
        "int8",
        f"Recommended: {model.value} + CPU INT8. Large-v3 can be substantially slower on CPU; actual speed depends on the processor and media.",
    )


def combination_warning(model: ModelChoice, device: DeviceChoice, hardware: HardwareInfo) -> str:
    effective_cpu = device == DeviceChoice.CPU or (
        device == DeviceChoice.AUTO and not hardware.cuda_available
    )
    if model == ModelChoice.LARGE_V3 and effective_cpu:
        return "Large-v3 on CPU may be very slow and require substantial RAM. The selection is allowed."
    if model == ModelChoice.LARGE_V3 and hardware.vram_gb is not None and hardware.vram_gb < 8:
        return (
            "Large-v3 may exceed available VRAM. Consider Medium or a memory-saving compute type."
        )
    return ""
