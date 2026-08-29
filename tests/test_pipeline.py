from __future__ import annotations

import json
from pathlib import Path

from telegram_media_transcriber.domain import (
    AppSettings,
    DeviceChoice,
    ModelChoice,
    RuntimeSelection,
    TranscriptionData,
)
from telegram_media_transcriber.input_package import analyze_input
from telegram_media_transcriber.model_manager import ModelDownloadCancelled
from telegram_media_transcriber.pipeline import JobControl, PipelineRequest, run_pipeline


class FakeBackend:
    def __init__(self, fail_marker: bool) -> None:
        self.fail_marker = fail_marker

    def transcribe(self, media_path: Path, language: str | None) -> TranscriptionData:
        payload = media_path.read_bytes()
        if self.fail_marker and payload == b"fail-once":
            raise RuntimeError("synthetic decode failure")
        return TranscriptionData("Synthetic transcript", language or "en", 0.8, 2.0)


def test_pipeline_continues_errors_and_resume_retries_failed(
    telegram_export: Path, tmp_path: Path
) -> None:
    package, _ = analyze_input(telegram_export)
    settings = AppSettings(model=ModelChoice.MEDIUM, cache_directory=str(tmp_path / "cache"))
    runtime = RuntimeSelection("cpu", "int8", "Synthetic CPU")
    output = tmp_path / "output"
    first = run_pipeline(
        PipelineRequest(package, settings, runtime, output, JobControl(), False),
        lambda update: None,
        backend_factory=lambda config: FakeBackend(True),
    )
    assert first.succeeded == 2
    assert first.failed == 1
    errors = json.loads((output / "errors.json").read_text(encoding="utf-8"))["errors"]
    assert len(errors) == 1
    second = run_pipeline(
        PipelineRequest(package, settings, runtime, output, JobControl(), True),
        lambda update: None,
        backend_factory=lambda config: FakeBackend(False),
    )
    assert second.skipped_from_checkpoint == 2
    assert second.succeeded == 1
    transcripts = json.loads((output / "transcripts.json").read_text(encoding="utf-8"))[
        "transcripts"
    ]
    assert len(transcripts) == 3


def test_cuda_runtime_failure_is_critical_and_never_retried_on_cpu(
    telegram_export: Path, tmp_path: Path
) -> None:
    package, _ = analyze_input(telegram_export)
    settings = AppSettings(
        device=DeviceChoice.CUDA,
        model=ModelChoice.SMALL,
        cache_directory=str(tmp_path / "cache"),
    )
    runtime = RuntimeSelection("cuda", "float16", "Synthetic GPU")

    class BrokenCudaBackend:
        def transcribe(self, media_path: Path, language: str | None) -> TranscriptionData:
            raise RuntimeError("CUDA out of memory")

    import pytest

    with pytest.raises(RuntimeError, match="CUDA"):
        run_pipeline(
            PipelineRequest(
                package,
                settings,
                runtime,
                tmp_path / "gpu-output",
                JobControl(),
                False,
            ),
            lambda update: None,
            backend_factory=lambda config: BrokenCudaBackend(),
        )


def test_stop_during_model_acquisition_finishes_as_stopped(
    telegram_export: Path, tmp_path: Path, monkeypatch
) -> None:
    import telegram_media_transcriber.pipeline as pipeline_module

    package, _ = analyze_input(telegram_export)
    settings = AppSettings(model=ModelChoice.SMALL, cache_directory=str(tmp_path / "cache"))
    runtime = RuntimeSelection("cpu", "int8", "Synthetic CPU")
    control = JobControl()
    control.request_stop()

    def cancelled_resolver(*args, **kwargs):
        raise ModelDownloadCancelled("cancelled")

    monkeypatch.setattr(pipeline_module, "resolve_model", cancelled_resolver)
    result = run_pipeline(
        PipelineRequest(
            package,
            settings,
            runtime,
            tmp_path / "cancelled-output",
            control,
            False,
        ),
        lambda update: None,
        backend_factory=pipeline_module.FasterWhisperBackend,
    )
    assert result.status.value == "stopped"
