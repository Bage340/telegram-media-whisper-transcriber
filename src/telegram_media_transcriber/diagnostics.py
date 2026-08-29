from __future__ import annotations

import importlib.metadata
import json
import logging
import os
import re
import sys
import threading
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Any

from telegram_media_transcriber import __version__
from telegram_media_transcriber.app_paths import AppPaths
from telegram_media_transcriber.domain import AppSettings, HardwareInfo

_HF_TOKEN_PATTERN = re.compile(r"\bhf_[A-Za-z0-9]{10,}\b", re.IGNORECASE)
_URL_CREDENTIAL_PATTERN = re.compile(
    r"\b([a-z][a-z0-9+.-]*://)[^\s/:@]+:[^\s/@]+@", re.IGNORECASE
)
_SENSITIVE_QUERY_PATTERN = re.compile(
    r"([?&](?:access[_-]?token|api[_-]?key|auth|client[_-]?secret|credential|"
    r"key|password|signature|token|x-amz-signature)=)[^&\s]+",
    re.IGNORECASE,
)


def redact_sensitive_text(value: object) -> str:
    text = str(value)
    text = _HF_TOKEN_PATTERN.sub("<redacted-hf-token>", text)
    text = _URL_CREDENTIAL_PATTERN.sub(r"\1<redacted>@", text)
    text = _SENSITIVE_QUERY_PATTERN.sub(r"\1<redacted>", text)
    home = str(Path.home())
    if home:
        text = re.sub(re.escape(home), "<USER_HOME>", text, flags=re.IGNORECASE)
    return text


class _RedactingFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        return redact_sensitive_text(super().format(record))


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
    handler.setFormatter(
        _RedactingFormatter(
            "%(asctime)s.%(msecs)03d | %(levelname)s | pid=%(process)d | "
            "thread=%(threadName)s | %(name)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
    )
    root.addHandler(handler)
    logging.captureWarnings(True)
    root.info("Logging initialized level=%s file=%s", level, log_file)
    return log_file


def install_exception_logging() -> None:
    def unhandled_exception(
        exception_type: type[BaseException],
        exception: BaseException,
        traceback,
    ) -> None:
        logging.getLogger("unhandled").critical(
            "Unhandled main-thread exception",
            exc_info=(exception_type, exception, traceback),
        )

    def unhandled_thread(args: threading.ExceptHookArgs) -> None:
        logging.getLogger("unhandled").critical(
            "Unhandled worker-thread exception thread=%s",
            args.thread.name if args.thread else "unknown",
            exc_info=(args.exc_type, args.exc_value, args.exc_traceback),
        )

    sys.excepthook = unhandled_exception
    threading.excepthook = unhandled_thread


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
    for package in ("huggingface-hub", "hf-xet", "httpx", "tqdm", "PySide6"):
        try:
            version = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            version = "not installed"
        logger.info("Package %s: %s", package, version)
    logger.info(
        "Model transport: regular HTTPS; HF_HUB_DISABLE_XET=%s; timeout=%s seconds",
        os.environ.get("HF_HUB_DISABLE_XET"),
        os.environ.get("HF_HUB_DOWNLOAD_TIMEOUT"),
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
        "cuda_reason": redact_sensitive_text(hardware.cuda_reason),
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
