from __future__ import annotations

import io
import os
import shutil
import time
from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Any, ClassVar

os.environ["HF_HUB_DISABLE_XET"] = "1"
os.environ["HF_HUB_DOWNLOAD_TIMEOUT"] = "30"
os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"

from huggingface_hub import snapshot_download
from huggingface_hub.errors import (
    IncompleteSnapshotError,
    LocalEntryNotFoundError,
)
from tqdm.auto import tqdm

from telegram_media_transcriber.model_cache import (
    require_cache_containment,
    snapshot_stats,
    validate_snapshot,
)
from telegram_media_transcriber.model_errors import (
    ModelDownloadCode,
    ModelDownloadError,
    _classify_error,
)

MODEL_REPOSITORIES = {
    "small": "Systran/faster-whisper-small",
    "medium": "Systran/faster-whisper-medium",
    "large-v3": "Systran/faster-whisper-large-v3",
}
MODEL_REVISIONS = {
    "small": "536b0662742c02347bc0e980a01041f333bce120",
    "medium": "08e178d48790749d25932bbc082711ddcfdfbc4f",
    "large-v3": "edaa852ec7e145841d8ffdb056a99866b5f0a478",
}
MODEL_ENDPOINT = "https://huggingface.co"
MODEL_ALLOW_PATTERNS = (
    "config.json",
    "model.bin",
    "preprocessor_config.json",
    "tokenizer.json",
    "vocabulary.json",
    "vocabulary.txt",
)

class ModelStage(StrEnum):
    CHECKING_CACHE = "checking_cache"
    PLANNING = "planning"
    DOWNLOADING = "downloading"
    VERIFYING = "verifying"
    READY = "ready"


@dataclass(frozen=True, slots=True)
class ModelProgress:
    stage: ModelStage
    model: str
    downloaded_bytes: int = 0
    total_bytes: int | None = None
    files_completed: int = 0
    files_total: int = 0
    bytes_per_second: float | None = None
    detail: str = ""


class ModelDownloadCancelled(Exception):
    """The user cancelled model acquisition."""


@dataclass(frozen=True, slots=True)
class _DownloadPlan:
    total_bytes: int
    missing_bytes: int
    files_total: int
    cached_files: int

    @property
    def cached_bytes(self) -> int:
        return self.total_bytes - self.missing_bytes


@dataclass(frozen=True, slots=True)
class _PinnedModel:
    repo_id: str
    revision: str


@dataclass(slots=True)
class _ProgressContext:
    model: str
    progress: Callable[[ModelProgress], None]
    cancelled: Callable[[], bool]
    total_bytes: int
    files_total: int
    downloaded_bytes: int
    session_transferred_bytes: int
    files_completed: int
    started_at: float

    def publish(self, *, detail: str) -> None:
        _raise_if_cancelled(self.cancelled)
        elapsed = time.monotonic() - self.started_at
        downloaded = max(0, self.downloaded_bytes)
        transferred = max(0, self.session_transferred_bytes)
        rate = transferred / elapsed if transferred and elapsed > 0 else None
        self.progress(
            ModelProgress(
                ModelStage.DOWNLOADING,
                self.model,
                downloaded_bytes=min(downloaded, self.total_bytes),
                total_bytes=self.total_bytes,
                files_completed=min(self.files_completed, self.files_total),
                files_total=self.files_total,
                bytes_per_second=rate,
                detail=detail,
            )
        )


_TQDM_SINK = io.StringIO()


class _ProgressTqdm(tqdm):
    _context: ClassVar[_ProgressContext]

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        self._progress_kind = _progress_kind(str(kwargs.get("desc", "")), kwargs.get("unit"))
        kwargs["file"] = _TQDM_SINK
        kwargs.setdefault("mininterval", 0)
        kwargs.setdefault("miniters", 1)
        super().__init__(*args, **kwargs)

    def display(self, msg: str | None = None, pos: int | None = None) -> bool:
        return True

    def update(self, n: int | float | None = 1) -> bool | None:
        _raise_if_cancelled(self._context.cancelled)
        increment = int(n or 0)
        result = super().update(n)
        if self._progress_kind == "reconstruction":
            self._context.downloaded_bytes += increment
            self._context.publish(detail="Downloading model files over HTTPS")
        elif self._progress_kind == "transfer":
            self._context.session_transferred_bytes = max(
                0, self._context.session_transferred_bytes + increment
            )
            self._context.publish(detail="Downloading model files over HTTPS")
        elif self._progress_kind == "files":
            self._context.files_completed = max(self._context.files_completed, int(self.n))
            self._context.publish(detail="Downloading model files over HTTPS")
        return result


class _SilentTqdm(tqdm):
    """Prevent console output during metadata-only planning in pythonw processes."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        kwargs["disable"] = True
        super().__init__(*args, **kwargs)

    def display(self, msg: str | None = None, pos: int | None = None) -> bool:
        return True


def resolve_model(
    model: str,
    cache_directory: Path,
    progress: Callable[[ModelProgress], None],
    cancelled: Callable[[], bool],
) -> Path:
    repo_id = MODEL_REPOSITORIES.get(model)
    if repo_id is None:
        supported = ", ".join(MODEL_REPOSITORIES)
        raise ModelDownloadError(
            ModelDownloadCode.INVALID_MODEL,
            f"Choose a supported model: {supported}.",
            f"Unsupported model name: {model!r}",
        )
    source = _PinnedModel(repo_id, MODEL_REVISIONS[model])

    try:
        cache_directory = cache_directory.expanduser().resolve()
        cache_directory.mkdir(parents=True, exist_ok=True)
        _emit(progress, cancelled, ModelStage.CHECKING_CACHE, model, detail="Checking local cache")
        cached_path = _find_cached_snapshot(source, cache_directory)
        if cached_path is not None:
            return _finish_cached_model(
                cached_path, cache_directory, model, progress, cancelled
            )
        plan = _plan_download(source, model, cache_directory, progress, cancelled)
        _ensure_disk_space(cache_directory, plan.missing_bytes)
        return _download_snapshot(
            source, model, cache_directory, plan, progress, cancelled
        )
    except ModelDownloadCancelled:
        raise
    except ModelDownloadError:
        raise
    except Exception as exc:
        raise _classify_error(exc) from exc


def _finish_cached_model(
    cached_path: Path,
    cache_directory: Path,
    model: str,
    progress: Callable[[ModelProgress], None],
    cancelled: Callable[[], bool],
) -> Path:
    _emit(progress, cancelled, ModelStage.VERIFYING, model, detail="Verifying cached model")
    cached_path = require_cache_containment(cached_path, cache_directory)
    validate_snapshot(cached_path, cache_directory)
    total_bytes, files_total = snapshot_stats(cached_path)
    _emit(
        progress,
        cancelled,
        ModelStage.READY,
        model,
        downloaded_bytes=total_bytes,
        total_bytes=total_bytes,
        files_completed=files_total,
        files_total=files_total,
        detail="Model is ready from the local cache",
    )
    return cached_path


def _plan_download(
    source: _PinnedModel,
    model: str,
    cache_directory: Path,
    progress: Callable[[ModelProgress], None],
    cancelled: Callable[[], bool],
) -> _DownloadPlan:
    _emit(progress, cancelled, ModelStage.PLANNING, model, detail="Checking download size")
    dry_run = snapshot_download(
        source.repo_id,
        revision=source.revision,
        cache_dir=cache_directory,
        allow_patterns=list(MODEL_ALLOW_PATTERNS),
        dry_run=True,
        max_workers=1,
        token=False,
        endpoint=MODEL_ENDPOINT,
        tqdm_class=_SilentTqdm,
    )
    if not isinstance(dry_run, list):
        raise TypeError(f"Unexpected dry-run result: {type(dry_run).__name__}")
    plan = _DownloadPlan(
        total_bytes=sum(int(item.file_size) for item in dry_run),
        missing_bytes=sum(int(item.file_size) for item in dry_run if item.will_download),
        files_total=len(dry_run),
        cached_files=sum(1 for item in dry_run if item.is_cached),
    )
    _emit(
        progress,
        cancelled,
        ModelStage.PLANNING,
        model,
        downloaded_bytes=plan.cached_bytes,
        total_bytes=plan.total_bytes,
        files_completed=plan.cached_files,
        files_total=plan.files_total,
        detail=(
            f"Download plan: {plan.missing_bytes} bytes in "
            f"{plan.files_total - plan.cached_files} files"
        ),
    )
    return plan


def _download_snapshot(
    source: _PinnedModel,
    model: str,
    cache_directory: Path,
    plan: _DownloadPlan,
    progress: Callable[[ModelProgress], None],
    cancelled: Callable[[], bool],
) -> Path:
    context = _ProgressContext(
        model=model,
        progress=progress,
        cancelled=cancelled,
        total_bytes=plan.total_bytes,
        files_total=plan.files_total,
        downloaded_bytes=plan.cached_bytes,
        session_transferred_bytes=0,
        files_completed=plan.cached_files,
        started_at=time.monotonic(),
    )
    progress_tqdm = type("ModelProgressTqdm", (_ProgressTqdm,), {"_context": context})
    context.publish(detail="Starting model download over HTTPS")
    downloaded = snapshot_download(
        source.repo_id,
        revision=source.revision,
        cache_dir=cache_directory,
        allow_patterns=list(MODEL_ALLOW_PATTERNS),
        dry_run=False,
        max_workers=1,
        tqdm_class=progress_tqdm,
        token=False,
        endpoint=MODEL_ENDPOINT,
    )
    if not isinstance(downloaded, str):
        raise TypeError(f"Unexpected snapshot result: {type(downloaded).__name__}")
    snapshot_path = require_cache_containment(Path(downloaded), cache_directory)
    _emit_complete(progress, cancelled, ModelStage.VERIFYING, model, plan, "Verifying downloaded model")
    validate_snapshot(snapshot_path, cache_directory)
    _emit_complete(progress, cancelled, ModelStage.READY, model, plan, "Model is ready")
    return snapshot_path


def _emit_complete(
    progress: Callable[[ModelProgress], None],
    cancelled: Callable[[], bool],
    stage: ModelStage,
    model: str,
    plan: _DownloadPlan,
    detail: str,
) -> None:
    _emit(
        progress,
        cancelled,
        stage,
        model,
        downloaded_bytes=plan.total_bytes,
        total_bytes=plan.total_bytes,
        files_completed=plan.files_total,
        files_total=plan.files_total,
        detail=detail,
    )


def _find_cached_snapshot(source: _PinnedModel, cache_directory: Path) -> Path | None:
    try:
        result = snapshot_download(
            source.repo_id,
            revision=source.revision,
            cache_dir=cache_directory,
            allow_patterns=list(MODEL_ALLOW_PATTERNS),
            local_files_only=True,
            max_workers=1,
            token=False,
            endpoint=MODEL_ENDPOINT,
        )
    except (LocalEntryNotFoundError, IncompleteSnapshotError):
        return None
    if not isinstance(result, str):
        raise TypeError(f"Unexpected cached snapshot result: {type(result).__name__}")
    return require_cache_containment(Path(result), cache_directory)


def _ensure_disk_space(cache_directory: Path, required_bytes: int) -> None:
    free_bytes = shutil.disk_usage(cache_directory).free
    if free_bytes < required_bytes:
        raise ModelDownloadError(
            ModelDownloadCode.DISK,
            "There is not enough free disk space for this model. Free space or choose another cache folder.",
            f"Required {required_bytes} bytes, available {free_bytes} bytes in {cache_directory}",
        )


def _emit(
    progress: Callable[[ModelProgress], None],
    cancelled: Callable[[], bool],
    stage: ModelStage,
    model: str,
    *,
    downloaded_bytes: int = 0,
    total_bytes: int | None = None,
    files_completed: int = 0,
    files_total: int = 0,
    detail: str = "",
) -> None:
    _raise_if_cancelled(cancelled)
    progress(
        ModelProgress(
            stage,
            model,
            downloaded_bytes,
            total_bytes,
            files_completed,
            files_total,
            detail=detail,
        )
    )


def _raise_if_cancelled(cancelled: Callable[[], bool]) -> None:
    if cancelled():
        raise ModelDownloadCancelled("Model download was cancelled.")


def _progress_kind(description: str, unit: object) -> str | None:
    if description.startswith("Reconstructing") and unit == "B":
        return "reconstruction"
    if description.startswith("Downloading bytes") and unit == "B":
        return "transfer"
    if "Fetching" in description:
        return "files"
    return None
