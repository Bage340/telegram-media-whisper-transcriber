from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from telegram_media_transcriber.cuda_runtime import prepare_cuda_runtime
from telegram_media_transcriber.domain import RuntimeSelection, SegmentData, TranscriptionData
from telegram_media_transcriber.errors import BackendUnavailableError

LOGGER = logging.getLogger(__name__)


class TranscriptionBackend(Protocol):
    def transcribe(self, media_path: Path, language: str | None) -> TranscriptionData: ...


@dataclass(frozen=True, slots=True)
class BackendConfiguration:
    model: str
    runtime: RuntimeSelection
    cache_directory: Path
    cpu_threads: int = 0
    model_path: Path | None = None


class FasterWhisperBackend:
    def __init__(self, configuration: BackendConfiguration) -> None:
        if configuration.runtime.device == "cuda":
            ready, reason = prepare_cuda_runtime()
            if not ready:
                raise BackendUnavailableError(reason)
        try:
            from faster_whisper import WhisperModel
        except (ImportError, OSError) as exc:
            raise BackendUnavailableError(
                "faster-whisper is unavailable. Re-run setup and review the installation log."
            ) from exc
        configuration.cache_directory.mkdir(parents=True, exist_ok=True)
        kwargs: dict[str, object] = {
            "device": configuration.runtime.device,
            "compute_type": configuration.runtime.compute_type,
        }
        model_source = configuration.model
        if configuration.model_path is not None:
            model_source = str(configuration.model_path)
            kwargs["local_files_only"] = True
        else:
            kwargs["download_root"] = str(configuration.cache_directory)
        if configuration.cpu_threads > 0:
            kwargs["cpu_threads"] = configuration.cpu_threads
        LOGGER.info(
            "Loading model=%s source=%s device=%s compute_type=%s cache=%s",
            configuration.model,
            model_source,
            configuration.runtime.device,
            configuration.runtime.compute_type,
            configuration.cache_directory,
        )
        try:
            self._model = WhisperModel(model_source, **kwargs)
        except Exception as exc:
            raise BackendUnavailableError(
                f"The model could not be loaded on {configuration.runtime.device.upper()}: {exc}"
            ) from exc
        active_device = str(getattr(self._model.model, "device", "")).casefold()
        if configuration.runtime.device == "cuda" and "cuda" not in active_device:
            raise BackendUnavailableError(
                "GPU mode was requested, but the loaded CTranslate2 model is not using CUDA."
            )

    def transcribe(self, media_path: Path, language: str | None) -> TranscriptionData:
        segments_iterator, info = self._model.transcribe(
            str(media_path),
            language=language,
            beam_size=5,
            vad_filter=True,
            condition_on_previous_text=False,
        )
        segments: list[SegmentData] = []
        text_parts: list[str] = []
        for segment in segments_iterator:
            text = str(segment.text).strip()
            if text:
                text_parts.append(text)
            segments.append(
                SegmentData(
                    float(segment.start),
                    float(segment.end),
                    text,
                    _optional_float(getattr(segment, "avg_logprob", None)),
                    _optional_float(getattr(segment, "no_speech_prob", None)),
                    _optional_float(getattr(segment, "compression_ratio", None)),
                )
            )
        probability = getattr(info, "language_probability", None)
        duration = getattr(info, "duration", None)
        return TranscriptionData(
            text=" ".join(text_parts).strip(),
            language=getattr(info, "language", None),
            language_probability=float(probability) if probability is not None else None,
            duration_seconds=float(duration) if duration is not None else None,
            segments=tuple(segments),
        )


def _optional_float(value: object) -> float | None:
    return float(value) if isinstance(value, (int, float)) else None
