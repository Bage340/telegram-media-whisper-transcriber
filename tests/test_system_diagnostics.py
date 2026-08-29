from __future__ import annotations

import json

import pytest

from telegram_media_transcriber.diagnostics import (
    anonymized_diagnostic_report,
    redact_sensitive_text,
)
from telegram_media_transcriber.domain import (
    AppSettings,
    DeviceChoice,
    HardwareInfo,
    ModelChoice,
)
from telegram_media_transcriber.errors import BackendUnavailableError
from telegram_media_transcriber.recommendations import recommend_configuration
from telegram_media_transcriber.system_info import resolve_runtime


def hardware(*, cuda: bool, vram: float | None = None, ram: float = 16) -> HardwareInfo:
    return HardwareInfo(
        os_name="Synthetic OS",
        python_version="3.x",
        cpu_name="Synthetic CPU",
        ram_gb=ram,
        gpu_name="Synthetic GPU" if cuda else None,
        vram_gb=vram,
        cuda_available=cuda,
        cuda_reason="synthetic reason",
    )


def test_recommendations_cover_gpu_and_cpu() -> None:
    assert recommend_configuration(hardware(cuda=True, vram=10)).model == ModelChoice.LARGE_V3
    assert recommend_configuration(hardware(cuda=False, ram=8)).model == ModelChoice.SMALL


def test_manual_gpu_has_no_cpu_fallback() -> None:
    settings = AppSettings(device=DeviceChoice.CUDA)
    with pytest.raises(BackendUnavailableError):
        resolve_runtime(settings, hardware(cuda=False))
    auto = AppSettings(device=DeviceChoice.AUTO)
    assert resolve_runtime(auto, hardware(cuda=False)).device == "cpu"


def test_diagnostics_are_allowlisted() -> None:
    report = anonymized_diagnostic_report(
        hardware(cuda=True, vram=8),
        AppSettings(output_directory="C:/private/home/export", cache_directory="C:/private/cache"),
        last_status="error",
    )
    parsed = json.loads(report)
    assert "output_directory" not in parsed
    assert "cache_directory" not in parsed
    assert "private" not in report
    assert set(parsed) <= {
        "application_version",
        "os",
        "python",
        "cpu",
        "ram_gb",
        "gpu",
        "vram_gb",
        "nvidia_driver",
        "cuda_available",
        "cuda_reason",
        "ctranslate2",
        "faster_whisper",
        "pyav",
        "cublas_runtime",
        "cudnn_runtime",
        "selected_device",
        "selected_model",
        "selected_language",
        "selected_compute_type",
        "last_status",
    }


def test_sensitive_log_values_are_redacted() -> None:
    fake_hf_token = "hf_" + "synthetic1234567890"
    api_key_name = "api_" + "key"
    text = redact_sensitive_text(
        "proxy=https://alice:secret@example.test "
        "socks=socks5://bob:private@example.test "
        f"token={fake_hf_token} "
        f"url=https://example.test/file?access_token=topsecret&{api_key_name}=another&part=1"
    )

    assert "alice" not in text
    assert "bob" not in text
    assert "private" not in text
    assert "secret" not in text
    assert fake_hf_token not in text
    assert "topsecret" not in text
    assert "another" not in text
    assert "<redacted" in text
