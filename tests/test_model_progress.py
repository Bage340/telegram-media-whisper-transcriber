from __future__ import annotations

import logging
from unittest.mock import Mock

import pytest

from telegram_media_transcriber.domain import JobStatus, ProgressUpdate
from telegram_media_transcriber.model_manager import ModelProgress, ModelStage
from telegram_media_transcriber.model_progress import ModelProgressReporter, estimate_remaining


@pytest.mark.parametrize(
    ("stage", "status", "message_key"),
    [
        (ModelStage.CHECKING_CACHE, JobStatus.CHECKING_MODEL, "detail.model_cache"),
        (ModelStage.PLANNING, JobStatus.CHECKING_MODEL, "detail.model_metadata"),
        (ModelStage.DOWNLOADING, JobStatus.DOWNLOADING_MODEL, "detail.model_download"),
        (ModelStage.VERIFYING, JobStatus.VERIFYING_MODEL, "detail.model_verify"),
    ],
)
def test_model_progress_maps_stage_and_translation_event(
    stage: ModelStage,
    status: JobStatus,
    message_key: str,
) -> None:
    updates: list[ProgressUpdate] = []
    reporter = ModelProgressReporter(
        updates.append,
        Mock(spec=logging.Logger),
        started_at=10.0,
        completed=2,
        total=8,
        clock=lambda: 13.0,
    )

    reporter.emit(ModelProgress(stage, "small", total_bytes=2048, files_total=3))

    assert updates == [
        ProgressUpdate(
            status,
            2,
            8,
            elapsed_seconds=3.0,
            downloaded_bytes=0,
            download_total_bytes=2048,
            download_files_total=3,
            message_key=message_key,
            message_values=(
                (("model", "small"), ("files", 3), ("size", "2.0 KiB"))
                if stage == ModelStage.DOWNLOADING
                else (("model", "small"),)
                if stage == ModelStage.CHECKING_CACHE
                else ()
            ),
        )
    ]


def test_ready_event_distinguishes_cached_and_downloaded_models() -> None:
    cached_updates: list[ProgressUpdate] = []
    cached = ModelProgressReporter(
        cached_updates.append,
        Mock(spec=logging.Logger),
        started_at=0.0,
        completed=0,
        total=1,
        clock=lambda: 1.0,
    )
    cached.emit(ModelProgress(ModelStage.READY, "small"))

    downloaded_updates: list[ProgressUpdate] = []
    downloaded = ModelProgressReporter(
        downloaded_updates.append,
        Mock(spec=logging.Logger),
        started_at=0.0,
        completed=0,
        total=1,
        clock=lambda: 1.0,
    )
    downloaded.emit(ModelProgress(ModelStage.DOWNLOADING, "small"))
    downloaded.emit(ModelProgress(ModelStage.READY, "small"))

    assert cached_updates[-1].message_key == "detail.model_cached"
    assert cached_updates[-1].message_values == (("model", "small"),)
    assert downloaded_updates[-1].message_key == ""
    assert downloaded_updates[-1].message_values == ()


def test_download_eta_and_logging_are_throttled_by_time_and_percent() -> None:
    now = 1.0
    logger = Mock(spec=logging.Logger)
    updates: list[ProgressUpdate] = []
    reporter = ModelProgressReporter(
        updates.append,
        logger,
        started_at=0.0,
        completed=0,
        total=1,
        clock=lambda: now,
    )

    reporter.emit(_download_update(5))
    now = 2.0
    reporter.emit(_download_update(9))
    now = 3.0
    reporter.emit(_download_update(10))
    now = 9.0
    reporter.emit(_download_update(11))

    assert [update.estimated_remaining_seconds for update in updates] == [9.5, 9.1, 9.0, 8.9]
    assert logger.info.call_count == 3
    assert estimate_remaining(12.0, 3, 9) == 24.0
    assert estimate_remaining(12.0, 0, 9) is None
    assert estimate_remaining(12.0, 9, 9) is None


def _download_update(downloaded_bytes: int) -> ModelProgress:
    return ModelProgress(
        ModelStage.DOWNLOADING,
        "small",
        downloaded_bytes=downloaded_bytes,
        total_bytes=100,
        files_completed=1,
        files_total=2,
        bytes_per_second=10.0,
        detail="Downloading",
    )
