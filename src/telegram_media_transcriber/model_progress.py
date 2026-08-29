from __future__ import annotations

import logging
import time
from collections.abc import Callable

from telegram_media_transcriber.domain import JobStatus, ProgressUpdate
from telegram_media_transcriber.model_manager import ModelProgress, ModelStage

ProgressCallback = Callable[[ProgressUpdate], None]
Clock = Callable[[], float]
MessageValue = tuple[str, str | int | float]

_STATUS_BY_STAGE = {
    ModelStage.CHECKING_CACHE: JobStatus.CHECKING_MODEL,
    ModelStage.PLANNING: JobStatus.CHECKING_MODEL,
    ModelStage.DOWNLOADING: JobStatus.DOWNLOADING_MODEL,
    ModelStage.VERIFYING: JobStatus.VERIFYING_MODEL,
    ModelStage.READY: JobStatus.VERIFYING_MODEL,
}


class ModelProgressReporter:
    """Translate model-manager progress into pipeline progress and logs."""

    def __init__(
        self,
        progress: ProgressCallback,
        logger: logging.Logger,
        *,
        started_at: float,
        completed: int,
        total: int,
        clock: Clock = time.monotonic,
    ) -> None:
        self._progress = progress
        self._logger = logger
        self._started_at = started_at
        self._completed = completed
        self._total = total
        self._clock = clock
        self._last_stage: ModelStage | None = None
        self._download_started = False
        self._last_download_log_at = 0.0
        self._last_download_log_percent = -1

    def emit(self, update: ModelProgress) -> None:
        stage_changed = update.stage != self._last_stage
        message_key, message_values = _translation_event(
            update,
            stage_changed=stage_changed,
            download_started=self._download_started,
        )
        if stage_changed and update.stage == ModelStage.DOWNLOADING:
            self._download_started = True
        self._last_stage = update.stage

        self._progress(
            ProgressUpdate(
                _STATUS_BY_STAGE[update.stage],
                self._completed,
                self._total,
                elapsed_seconds=self._clock() - self._started_at,
                estimated_remaining_seconds=download_eta(update),
                downloaded_bytes=update.downloaded_bytes,
                download_total_bytes=update.total_bytes,
                download_bytes_per_second=update.bytes_per_second,
                download_files_completed=update.files_completed,
                download_files_total=update.files_total,
                message_key=message_key,
                message_values=message_values,
            )
        )
        self._log(update)

    def _log(self, update: ModelProgress) -> None:
        now = self._clock()
        percent = (
            int(update.downloaded_bytes * 100 / update.total_bytes) if update.total_bytes else 0
        )
        should_log = (
            update.stage != ModelStage.DOWNLOADING
            or now - self._last_download_log_at >= 5
            or percent // 10 > self._last_download_log_percent // 10
        )
        if not should_log:
            return
        self._last_download_log_at = now
        self._last_download_log_percent = percent
        self._logger.info(
            "Model stage=%s model=%s bytes=%s/%s files=%s/%s speed_bps=%s detail=%s",
            update.stage,
            update.model,
            update.downloaded_bytes,
            update.total_bytes,
            update.files_completed,
            update.files_total,
            round(update.bytes_per_second, 1) if update.bytes_per_second else None,
            update.detail,
        )


def estimate_remaining(elapsed: float, processed: int, total: int) -> float | None:
    if processed <= 0 or total <= processed:
        return None
    return elapsed / processed * (total - processed)


def realtime_factor(media_seconds: float, elapsed: float) -> float | None:
    if media_seconds <= 0 or elapsed <= 0:
        return None
    return media_seconds / elapsed


def download_eta(update: ModelProgress) -> float | None:
    if not update.bytes_per_second or not update.total_bytes:
        return None
    return max(0.0, (update.total_bytes - update.downloaded_bytes) / update.bytes_per_second)


def _translation_event(
    update: ModelProgress,
    *,
    stage_changed: bool,
    download_started: bool,
) -> tuple[str, tuple[MessageValue, ...]]:
    if not stage_changed:
        return "", ()
    if update.stage == ModelStage.CHECKING_CACHE:
        return "detail.model_cache", (("model", update.model),)
    if update.stage == ModelStage.PLANNING:
        return "detail.model_metadata", ()
    if update.stage == ModelStage.DOWNLOADING:
        return (
            "detail.model_download",
            (
                ("model", update.model),
                ("files", update.files_total),
                ("size", _format_bytes(update.total_bytes or 0)),
            ),
        )
    if update.stage == ModelStage.VERIFYING:
        return "detail.model_verify", ()
    if update.stage == ModelStage.READY and not download_started:
        return "detail.model_cached", (("model", update.model),)
    return "", ()


def _format_bytes(byte_count: int) -> str:
    value = float(max(0, byte_count))
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if value < 1024 or unit == "TiB":
            return f"{value:.1f} {unit}"
        value /= 1024
    return f"{value:.1f} TiB"
