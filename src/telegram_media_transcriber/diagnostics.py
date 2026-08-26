from __future__ import annotations

import json
import logging
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Any

from telegram_media_transcriber import __version__
from telegram_media_transcriber.app_paths import AppPaths
from telegram_media_transcriber.domain import AppSettings, HardwareInfo


def configure_logging(level: str = "INFO") -> Path:
    paths = AppPaths.discover()
    log_file = paths.log_dir / "application.log"
    root = logging.getLogger()
    root.setLevel(getattr(logging, level, logging.INFO))
    for handler in list(root.handlers):
        if getattr(handler, "_transcriber_handler", False):
            root.removeHandler(handler)
            handler.close()
    handler = RotatingFileHandler(
        log_file,
        maxBytes=5 * 1024 * 1024,
        backupCount=3,
        encoding="utf-8",
    )
    handler._transcriber_handler = True  # type: ignore[attr-defined]
    handler.setFormatter(logging.Formatter("%(asctime)s | %(levelname)s | %(name)s | %(message)s"))
    root.addHandler(handler)
    return log_file


def log_environment(logger: logging.Logger, hardware: HardwareInfo) -> None:
    logger.info("Application version: %s", __version__)
    logger.info("OS: %s", hardware.os_name)
    logger.info("Python: %s", hardware.python_version)
    logger.info("CPU: %s; RAM GiB: %s", hardware.cpu_name, hardware.ram_gb)
    logger.info(
        "GPU: %s; VRAM GiB: %s; driver: %s; CUDA available: %s; reason: %s",
        hardware.gpu_name,
        hardware.vram_gb,
        hardware.nvidia_driver,
        hardware.cuda_available,
        hardware.cuda_reason,
    )
    logger.info(
        "CTranslate2: %s; faster-whisper: %s; PyAV: %s; cuBLAS: %s; cuDNN: %s",
        hardware.ctranslate2_version,
        hardware.faster_whisper_version,
        hardware.pyav_version,
        hardware.cublas_version,
        hardware.cudnn_version,
    )


def anonymized_diagnostic_report(
    hardware: HardwareInfo,
    settings: AppSettings,
    *,
    last_status: str,
) -> str:
    allowlisted: dict[str, Any] = {
        "application_version": __version__,
        "os": hardware.os_name,
        "python": hardware.python_version,
        "cpu": hardware.cpu_name,
        "ram_gb": hardware.ram_gb,
        "gpu": hardware.gpu_name,
        "vram_gb": hardware.vram_gb,
        "nvidia_driver": hardware.nvidia_driver,
        "cuda_available": hardware.cuda_available,
        "cuda_reason": hardware.cuda_reason,
        "ctranslate2": hardware.ctranslate2_version,
        "faster_whisper": hardware.faster_whisper_version,
        "pyav": hardware.pyav_version,
        "cublas_runtime": hardware.cublas_version,
        "cudnn_runtime": hardware.cudnn_version,
        "selected_device": settings.device.value,
        "selected_model": settings.model.value,
        "selected_language": settings.language.value,
        "selected_compute_type": settings.compute_type,
        "last_status": last_status,
    }
    return json.dumps(allowlisted, ensure_ascii=False, indent=2)
