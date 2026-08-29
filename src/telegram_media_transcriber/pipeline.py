from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from telegram_media_transcriber.app_paths import AppPaths
from telegram_media_transcriber.backend import (
    BackendConfiguration,
    FasterWhisperBackend,
    TranscriptionBackend,
)
from telegram_media_transcriber.checkpoint import Checkpoint, media_key
from telegram_media_transcriber.domain import (
    AppSettings,
    FailureRecord,
    JobStatus,
    MediaMessage,
    ProgressUpdate,
    RuntimeSelection,
    SessionState,
    TranscriptionData,
    TranscriptRecord,
)
from telegram_media_transcriber.errors import BackendUnavailableError
from telegram_media_transcriber.input_package import InputPackage
from telegram_media_transcriber.model_manager import (
    ModelDownloadCancelled,
    ModelDownloadError,
    resolve_model,
)
from telegram_media_transcriber.model_progress import (
    ModelProgressReporter,
    estimate_remaining,
    realtime_factor,
)
from telegram_media_transcriber.output_store import OutputStore

LOGGER = logging.getLogger(__name__)
ProgressCallback = Callable[[ProgressUpdate], None]
BackendFactory = Callable[[BackendConfiguration], TranscriptionBackend]


@dataclass(frozen=True, slots=True)
class PipelineResult:
    status: JobStatus
    succeeded: int
    failed: int
    skipped_from_checkpoint: int
    output_directory: Path


@dataclass(frozen=True, slots=True)
class PipelineRequest:
    package: InputPackage
    settings: AppSettings
    runtime: RuntimeSelection
    output_directory: Path
    control: JobControl
    resume: bool


class JobControl:
    def __init__(self) -> None:
        self._stop_event = threading.Event()
        self._pause_event = threading.Event()
        self._pause_event.set()

    def request_stop(self) -> None:
        self._stop_event.set()
        self._pause_event.set()

    def pause(self) -> None:
        self._pause_event.clear()

    def resume(self) -> None:
        self._pause_event.set()

    @property
    def stopped(self) -> bool:
        return self._stop_event.is_set()

    @property
    def paused(self) -> bool:
        return not self._pause_event.is_set()

    def wait_if_paused(self) -> bool:
        while not self._pause_event.wait(timeout=0.2):
            if self.stopped:
                return False
        return not self.stopped


def checkpoint_parameters(settings: AppSettings, runtime: RuntimeSelection) -> dict[str, object]:
    return {
        "model": settings.model.value,
        "language": settings.language.value,
        "device": runtime.device,
        "compute_type": runtime.compute_type,
        "include_context": settings.include_context,
        "context_before": settings.context_before,
        "context_after": settings.context_after,
    }


def run_pipeline(
    request: PipelineRequest,
    progress: ProgressCallback,
    backend_factory: BackendFactory = FasterWhisperBackend,
) -> PipelineResult:
    return _PipelineExecution(request, progress, backend_factory).run()


class _PipelineExecution:
    def __init__(
        self,
        request: PipelineRequest,
        progress: ProgressCallback,
        backend_factory: BackendFactory,
    ) -> None:
        self.request = request
        self.progress = progress
        self.started = time.monotonic()
        self.checkpoint_path = request.output_directory / "checkpoint.json"
        self.parameters = checkpoint_parameters(request.settings, request.runtime)
        self.checkpoint = self._load_checkpoint()
        self.store = OutputStore(request.output_directory, resume=request.resume)
        self.total = len(request.package.messages)
        self.skipped = sum(
            media_key(message.message_id, message.relative_path, message.chat_id)
            in self.checkpoint.completed_keys
            for message in request.package.messages
        )
        self.session = self._create_session()
        self.backend_factory = backend_factory
        self.backend: TranscriptionBackend
        self.succeeded = 0
        self.failed = 0
        self.processed = 0
        self.processed_duration = 0.0
        self.model_path: Path | None = None
        self.model_progress = ModelProgressReporter(
            progress,
            LOGGER,
            started_at=self.started,
            completed=self.skipped,
            total=self.total,
        )

    def run(self) -> PipelineResult:
        self.store.write_session(self.session)
        if self.backend_factory is FasterWhisperBackend:
            try:
                self.model_path = resolve_model(
                    self.request.settings.model.value,
                    self._cache_directory(),
                    self.model_progress.emit,
                    lambda: self.request.control.stopped,
                )
            except ModelDownloadCancelled:
                LOGGER.info("Model acquisition cancelled by user")
                return self._finalize()
            except ModelDownloadError as exc:
                LOGGER.error(
                    "Model acquisition failed code=%s technical=%s",
                    exc.code,
                    exc.technical_detail,
                )
                raise
            if self.request.control.stopped:
                return self._finalize()
        self.progress(
            ProgressUpdate(
                JobStatus.LOADING_MODEL,
                self.skipped,
                self.total,
                message_key="detail.model_load",
                message_values=(
                    ("model", self.request.settings.model.value),
                    ("device", self.request.runtime.device.upper()),
                    ("compute", self.request.runtime.compute_type.upper()),
                ),
            )
        )
        self.backend = self.backend_factory(self._backend_configuration())
        for message in self.request.package.messages:
            key = media_key(message.message_id, message.relative_path, message.chat_id)
            if key in self.checkpoint.completed_keys:
                continue
            if self.request.control.stopped or not self.request.control.wait_if_paused():
                break
            self._emit_current_progress(message)
            self._process_message(message, key)
            self.processed += 1
            self.session.completed_count = self.store.record_count
            self.session.failed_count = self.store.error_count
            self.session.status = JobStatus.TRANSCRIBING
            self.store.write_session(self.session)
        return self._finalize()

    def _load_checkpoint(self) -> Checkpoint:
        if self.request.resume and self.checkpoint_path.exists():
            checkpoint = Checkpoint.load(self.checkpoint_path)
            checkpoint.validate(self.request.package.fingerprint, self.parameters)
            return checkpoint
        checkpoint = Checkpoint.create(self.request.package.fingerprint, self.parameters)
        checkpoint.save(self.checkpoint_path)
        return checkpoint

    def _create_session(self) -> SessionState:
        return SessionState(
            status=JobStatus.CHECKING_MODEL,
            source_fingerprint=self.request.package.fingerprint,
            model=self.request.settings.model.value,
            device=self.request.runtime.device,
            compute_type=self.request.runtime.compute_type,
            language=self.request.settings.language.value,
            started_at=datetime.now(UTC).isoformat(),
            skipped_count=self.skipped,
            metadata={"total_candidates": self.total},
        )

    def _backend_configuration(self) -> BackendConfiguration:
        settings = self.request.settings
        return BackendConfiguration(
            settings.model.value,
            self.request.runtime,
            self._cache_directory(),
            settings.cpu_threads,
            self.model_path,
        )

    def _cache_directory(self) -> Path:
        return (
            Path(self.request.settings.cache_directory)
            if self.request.settings.cache_directory
            else AppPaths.discover().model_cache_dir
        )

    def _emit_current_progress(self, message: MediaMessage) -> None:
        elapsed = time.monotonic() - self.started
        completed = self.skipped + self.processed
        self.progress(
            ProgressUpdate(
                JobStatus.TRANSCRIBING,
                completed,
                self.total,
                current_file=Path(message.relative_path).name,
                current_sender=message.sender,
                current_date=message.date,
                current_type=message.media_kind.value,
                message_key="detail.transcribing",
                elapsed_seconds=elapsed,
                estimated_remaining_seconds=estimate_remaining(elapsed, completed, self.total),
                realtime_factor=realtime_factor(self.processed_duration, elapsed),
            )
        )

    def _process_message(self, message: MediaMessage, key: str) -> None:
        item_started = time.monotonic()
        LOGGER.info(
            "Processing message_id=%s type=%s media=%s",
            message.message_id,
            message.media_kind.value,
            message.relative_path,
        )
        try:
            with self.request.package.materialize(message) as media_path:
                language = self.request.settings.language.value
                transcription = self.backend.transcribe(
                    media_path, None if language == "auto" else language
                )
            record = self._transcript_record(message, transcription, item_started)
            self.store.add_transcript(record)
            self.checkpoint.completed_keys.add(key)
            self.checkpoint.save(self.checkpoint_path)
            self.succeeded += 1
            self.processed_duration += record.duration_seconds or 0.0
            LOGGER.info("Completed message_id=%s", message.message_id)
        except Exception as exc:
            if _is_critical_backend_error(exc, self.request.runtime):
                raise
            self.failed += 1
            LOGGER.exception(
                "Failed message_id=%s media=%s", message.message_id, message.relative_path
            )
            self.store.add_failure(
                FailureRecord(
                    message_id=message.message_id,
                    relative_path=message.relative_path,
                    category=type(exc).__name__,
                    message=str(exc),
                    chat_name=message.chat_name,
                    chat_id=message.chat_id,
                )
            )

    def _transcript_record(
        self,
        message: MediaMessage,
        transcription: TranscriptionData,
        item_started: float,
    ) -> TranscriptRecord:
        settings = self.request.settings
        return TranscriptRecord(
            message_id=message.message_id,
            date=message.date,
            sender=message.sender,
            sender_id=message.sender_id,
            media_type=message.media_kind.value,
            relative_path=message.relative_path,
            duration_seconds=transcription.duration_seconds or message.duration_seconds,
            text=transcription.text,
            detected_language=transcription.language,
            language_probability=transcription.language_probability,
            context_before=message.context.before if settings.include_context else (),
            context_after=message.context.after if settings.include_context else (),
            processing_seconds=round(time.monotonic() - item_started, 3),
            segments=transcription.segments,
            chat_name=message.chat_name,
            chat_id=message.chat_id,
        )

    def _finalize(self) -> PipelineResult:
        stopped = self.request.control.stopped
        final_status = (
            JobStatus.STOPPED
            if stopped
            else JobStatus.COMPLETE_WITH_ERRORS
            if self.store.error_count
            else JobStatus.COMPLETE
        )
        self.session.status = final_status
        self.session.finished_at = datetime.now(UTC).isoformat()
        self.session.completed_count = self.store.record_count
        self.session.failed_count = self.store.error_count
        self.session.stopped_by_user = stopped
        self.store.finalize()
        self.store.write_session(self.session)
        elapsed = time.monotonic() - self.started
        self.progress(
            ProgressUpdate(
                final_status,
                self.skipped + self.processed,
                self.total,
                message_key="detail.stopped" if stopped else "detail.complete",
                elapsed_seconds=elapsed,
                realtime_factor=realtime_factor(self.processed_duration, elapsed),
            )
        )
        return PipelineResult(
            final_status,
            self.succeeded,
            self.failed,
            self.skipped,
            self.request.output_directory,
        )


def _is_critical_backend_error(exc: Exception, runtime: RuntimeSelection) -> bool:
    if isinstance(exc, BackendUnavailableError):
        return True
    if runtime.device != "cuda":
        return False
    message = str(exc).casefold()
    critical_markers = (
        "cuda",
        "cublas",
        "cudnn",
        "out of memory",
        "driver",
        "device lost",
    )
    return isinstance(exc, RuntimeError) and any(marker in message for marker in critical_markers)
