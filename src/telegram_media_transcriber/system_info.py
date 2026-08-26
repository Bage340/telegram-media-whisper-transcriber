from __future__ import annotations

import importlib.metadata
import os
import platform
import subprocess
import sys
from typing import Final

import psutil

from telegram_media_transcriber.cuda_runtime import prepare_cuda_runtime
from telegram_media_transcriber.domain import (
    AppSettings,
    DeviceChoice,
    HardwareInfo,
    RuntimeSelection,
)
from telegram_media_transcriber.errors import BackendUnavailableError

_CREATE_NO_WINDOW: Final[int] = 0x08000000 if os.name == "nt" else 0


def _package_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def _cpu_name() -> str:
    name = platform.processor().strip()
    if name:
        return name
    if os.name == "nt":
        return os.environ.get("PROCESSOR_IDENTIFIER", "Unknown CPU")
    return "Unknown CPU"


def _query_nvidia_smi() -> tuple[str | None, float | None, str | None]:
    command = [
        "nvidia-smi",
        "--query-gpu=name,memory.total,driver_version",
        "--format=csv,noheader,nounits",
    ]
    try:
        result = subprocess.run(
            command,
            capture_output=True,
            text=True,
            timeout=8,
            check=True,
            creationflags=_CREATE_NO_WINDOW,
        )
        first_line = next((line for line in result.stdout.splitlines() if line.strip()), "")
        parts = [part.strip() for part in first_line.split(",")]
        if len(parts) < 3:
            return None, None, None
        return parts[0], round(float(parts[1]) / 1024, 1), parts[2]
    except (OSError, subprocess.SubprocessError, ValueError):
        return None, None, None


def _ctranslate_cuda_count() -> tuple[int, str]:
    try:
        import ctranslate2

        count = int(ctranslate2.get_cuda_device_count())
        if count > 0:
            return count, "CUDA device detected by CTranslate2."
        return 0, "CTranslate2 did not detect a usable CUDA device."
    except (ImportError, OSError, RuntimeError) as exc:
        return 0, f"CTranslate2 CUDA check failed: {exc}"


def detect_hardware() -> HardwareInfo:
    gpu_name, vram_gb, driver = _query_nvidia_smi()
    dll_ready, dll_reason = prepare_cuda_runtime()
    cuda_count, cuda_reason = _ctranslate_cuda_count() if dll_ready else (0, dll_reason)
    if gpu_name and cuda_count == 0:
        cuda_reason = (
            "NVIDIA hardware was found, but CTranslate2 cannot use CUDA. "
            "Check the CUDA runtime libraries and the troubleshooting guide."
        )
    return HardwareInfo(
        os_name=f"{platform.system()} {platform.release()}",
        python_version=platform.python_version(),
        cpu_name=_cpu_name(),
        ram_gb=round(psutil.virtual_memory().total / 1024**3, 1),
        gpu_name=gpu_name,
        vram_gb=vram_gb,
        cuda_available=cuda_count > 0,
        cuda_reason=cuda_reason,
        nvidia_driver=driver,
        ctranslate2_version=_package_version("ctranslate2"),
        faster_whisper_version=_package_version("faster-whisper"),
        pyav_version=_package_version("av"),
        cublas_version=_package_version("nvidia-cublas-cu12"),
        cudnn_version=_package_version("nvidia-cudnn-cu12"),
    )


def resolve_runtime(settings: AppSettings, hardware: HardwareInfo) -> RuntimeSelection:
    if settings.device == DeviceChoice.CUDA:
        if not hardware.cuda_available:
            raise BackendUnavailableError(
                "GPU (CUDA) was selected, but it is unavailable. " + hardware.cuda_reason
            )
        device = "cuda"
    elif settings.device == DeviceChoice.CPU:
        device = "cpu"
    else:
        device = "cuda" if hardware.cuda_available else "cpu"
    requested_compute = settings.compute_type.casefold()
    if requested_compute == "auto":
        compute_type = "float16" if device == "cuda" else "int8"
    else:
        allowed = _supported_compute_types(device)
        if requested_compute not in allowed[device]:
            raise BackendUnavailableError(
                f"Compute type '{requested_compute}' is not supported by the selected {device.upper()} mode."
            )
        compute_type = requested_compute
    display = hardware.gpu_name or "CUDA GPU" if device == "cuda" else hardware.cpu_name
    return RuntimeSelection(device, compute_type, display)


def _supported_compute_types(device: str) -> dict[str, set[str]]:
    defaults = {
        "cuda": {"float16", "float32", "int8_float16", "int8"},
        "cpu": {"int8", "float32"},
    }
    try:
        import ctranslate2

        supported = set(ctranslate2.get_supported_compute_types(device))
    except (ImportError, OSError, RuntimeError):
        return defaults
    defaults[device] &= supported
    return defaults


def runtime_environment() -> dict[str, str]:
    return {
        "python_executable": sys.executable,
        "python_version": platform.python_version(),
        "platform": platform.platform(),
    }
