from __future__ import annotations

import os
import sys
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest
from huggingface_hub.errors import HfHubHTTPError, LocalEntryNotFoundError

import telegram_media_transcriber.model_manager as manager
from telegram_media_transcriber.model_errors import (
    ModelDownloadCode as ExtractedModelDownloadCode,
)
from telegram_media_transcriber.model_errors import (
    ModelDownloadError as ExtractedModelDownloadError,
)
from telegram_media_transcriber.model_manager import (
    MODEL_ALLOW_PATTERNS,
    MODEL_REPOSITORIES,
    ModelDownloadCancelled,
    ModelDownloadCode,
    ModelDownloadError,
    ModelProgress,
    ModelStage,
    resolve_model,
)


def _write_snapshot(path: Path, *, vocabulary: str = "vocabulary.json") -> Path:
    path.mkdir(parents=True)
    for name in ("config.json", "model.bin", "tokenizer.json", vocabulary):
        (path / name).write_bytes(name.encode())
    return path


def _cache_miss(*args: object, **kwargs: object) -> str:
    raise LocalEntryNotFoundError("synthetic cache miss")


def test_environment_disables_xet_before_hub_use() -> None:
    assert os.environ["HF_HUB_DISABLE_XET"] == "1"
    assert os.environ["HF_HUB_DOWNLOAD_TIMEOUT"] == "30"
    assert os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] == "1"


def test_model_errors_are_reexported_from_model_manager() -> None:
    assert ModelDownloadCode is ExtractedModelDownloadCode
    assert ModelDownloadError is ExtractedModelDownloadError


def test_repository_allowlist_is_explicit() -> None:
    assert MODEL_REPOSITORIES == {
        "small": "Systran/faster-whisper-small",
        "medium": "Systran/faster-whisper-medium",
        "large-v3": "Systran/faster-whisper-large-v3",
    }
    assert set(MODEL_ALLOW_PATTERNS) == {
        "config.json",
        "model.bin",
        "preprocessor_config.json",
        "tokenizer.json",
        "vocabulary.json",
        "vocabulary.txt",
    }


def test_cache_hit_never_uses_network(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    cache = tmp_path / "cache"
    snapshot = _write_snapshot(cache / "snapshot", vocabulary="vocabulary.txt")
    calls: list[dict[str, object]] = []

    def fake_snapshot_download(*args: object, **kwargs: object) -> str:
        calls.append(kwargs)
        assert kwargs["local_files_only"] is True
        assert kwargs["token"] is False
        assert kwargs["endpoint"] == "https://huggingface.co"
        return str(snapshot)

    monkeypatch.setattr(manager, "snapshot_download", fake_snapshot_download)
    updates: list[ModelProgress] = []
    result = resolve_model("small", cache, updates.append, lambda: False)

    assert result == snapshot.resolve()
    assert len(calls) == 1
    assert updates[-1].stage is ModelStage.READY
    assert "local cache" in updates[-1].detail


def test_online_success_uses_dry_run_disk_preflight_and_progress(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    snapshot = tmp_path / "cache" / "snapshot"
    calls: list[dict[str, object]] = []
    disk_requirements: list[int] = []

    def fake_snapshot_download(*args: object, **kwargs: object) -> object:
        calls.append(kwargs)
        if kwargs.get("local_files_only"):
            return _cache_miss()
        if kwargs.get("dry_run"):
            return [
                SimpleNamespace(file_size=4, will_download=False, is_cached=True),
                SimpleNamespace(file_size=6, will_download=True, is_cached=False),
                SimpleNamespace(file_size=8, will_download=True, is_cached=False),
                SimpleNamespace(file_size=10, will_download=True, is_cached=False),
            ]
        _write_snapshot(snapshot)
        tqdm_class = kwargs["tqdm_class"]
        byte_bar = tqdm_class(desc="Reconstructing (incomplete total...)", total=24, unit="B")
        byte_bar.update(14)
        byte_bar.update(10)
        byte_bar.close()
        file_bar = tqdm_class(desc="Fetching 4 files", total=4, unit="it")
        file_bar.update(4)
        file_bar.close()
        return str(snapshot)

    def fake_preflight(path: Path, required_bytes: int) -> None:
        assert path == (tmp_path / "cache").resolve()
        disk_requirements.append(required_bytes)

    monkeypatch.setattr(manager, "snapshot_download", fake_snapshot_download)
    monkeypatch.setattr(manager, "_ensure_disk_space", fake_preflight)
    updates: list[ModelProgress] = []

    result = resolve_model("medium", tmp_path / "cache", updates.append, lambda: False)

    assert result == snapshot.resolve()
    assert disk_requirements == [24]
    assert calls[1]["dry_run"] is True
    assert calls[1]["tqdm_class"] is manager._SilentTqdm
    assert calls[2]["dry_run"] is False
    assert calls[2]["max_workers"] == 1
    assert calls[2]["allow_patterns"] == list(MODEL_ALLOW_PATTERNS)
    assert all(call["token"] is False for call in calls)
    assert all(call["endpoint"] == "https://huggingface.co" for call in calls)
    assert all(call["revision"] for call in calls)
    assert any(
        update.stage is ModelStage.PLANNING
        and update.total_bytes == 28
        and update.files_total == 4
        for update in updates
    )
    assert any(
        update.stage is ModelStage.DOWNLOADING and update.downloaded_bytes == 28
        for update in updates
    )
    assert updates[-1] == ModelProgress(
        ModelStage.READY,
        "medium",
        downloaded_bytes=28,
        total_bytes=28,
        files_completed=4,
        files_total=4,
        detail="Model is ready",
    )


def test_metadata_progress_does_not_require_console_stderr(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(sys, "stderr", None)

    progress = manager._SilentTqdm(desc="Planning", total=1, unit="B")
    progress.update(1)
    progress.close()


def test_download_progress_close_does_not_require_console_stderr(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    updates: list[ModelProgress] = []
    context = manager._ProgressContext(
        model="large-v3",
        progress=updates.append,
        cancelled=lambda: False,
        total_bytes=10,
        files_total=1,
        downloaded_bytes=0,
        session_transferred_bytes=0,
        files_completed=0,
        started_at=0.0,
    )
    progress_tqdm = type(
        "WindowedModelProgressTqdm", (manager._ProgressTqdm,), {"_context": context}
    )
    monkeypatch.setattr(sys, "stderr", None)

    progress = progress_tqdm(desc="Fetching 1 files", total=1, unit="it")
    progress.update(1)
    progress.close()

    assert updates[-1].files_completed == 1


def test_download_rate_excludes_bytes_already_in_cache(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    updates: list[ModelProgress] = []
    context = manager._ProgressContext(
        model="small",
        progress=updates.append,
        cancelled=lambda: False,
        total_bytes=1_000,
        files_total=4,
        downloaded_bytes=400,
        session_transferred_bytes=0,
        files_completed=1,
        started_at=10.0,
    )
    monkeypatch.setattr(manager.time, "monotonic", lambda: 12.0)

    context.publish(detail="Starting")

    assert updates[-1].downloaded_bytes == 400
    assert updates[-1].bytes_per_second is None

    context.downloaded_bytes += 100
    context.session_transferred_bytes += 100
    monkeypatch.setattr(manager.time, "monotonic", lambda: 14.0)
    context.publish(detail="Downloading")

    assert updates[-1].downloaded_bytes == 500
    assert updates[-1].bytes_per_second == 25.0


def test_resumed_partial_bytes_do_not_inflate_transfer_rate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    updates: list[ModelProgress] = []
    context = manager._ProgressContext(
        model="small",
        progress=updates.append,
        cancelled=lambda: False,
        total_bytes=1_300,
        files_total=4,
        downloaded_bytes=400,
        session_transferred_bytes=0,
        files_completed=1,
        started_at=10.0,
    )
    progress_tqdm = type(
        "TestModelProgressTqdm", (manager._ProgressTqdm,), {"_context": context}
    )
    monkeypatch.setattr(manager.time, "monotonic", lambda: 12.0)

    reconstruction = progress_tqdm(
        desc="Reconstructing (incomplete total...)", total=900, unit="B"
    )
    reconstruction.update(800)
    transfer = progress_tqdm(desc="Downloading bytes", total=0, unit="B")
    transfer.update(100)

    assert updates[-1].downloaded_bytes == 1_200
    assert updates[-1].bytes_per_second == 50.0
    assert context.session_transferred_bytes == 100


def test_snapshot_outside_cache_is_rejected(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    snapshot = _write_snapshot(tmp_path / "outside")
    monkeypatch.setattr(manager, "snapshot_download", lambda *args, **kwargs: str(snapshot))

    with pytest.raises(ModelDownloadError) as caught:
        resolve_model("small", tmp_path / "cache", lambda update: None, lambda: False)

    assert caught.value.code is ModelDownloadCode.CORRUPTION
    assert "outside cache root" in caught.value.technical_detail


def test_cancellation_from_tqdm_is_distinct(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    download_started = False

    def fake_snapshot_download(*args: object, **kwargs: object) -> object:
        nonlocal download_started
        if kwargs.get("local_files_only"):
            return _cache_miss()
        if kwargs.get("dry_run"):
            return [SimpleNamespace(file_size=10, will_download=True, is_cached=False)]
        download_started = True
        bar = kwargs["tqdm_class"](desc="Reconstructing model", total=10, unit="B")
        bar.update(1)
        return "unreachable"

    monkeypatch.setattr(manager, "snapshot_download", fake_snapshot_download)
    monkeypatch.setattr(manager, "_ensure_disk_space", lambda path, size: None)

    with pytest.raises(ModelDownloadCancelled, match="cancelled"):
        resolve_model("small", tmp_path / "cache", lambda update: None, lambda: download_started)


@pytest.mark.parametrize("missing", ["config.json", "model.bin", "tokenizer.json"])
def test_validation_rejects_empty_required_file(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, missing: str
) -> None:
    snapshot = _write_snapshot(tmp_path / "cache" / "snapshot")
    (snapshot / missing).write_bytes(b"")
    monkeypatch.setattr(manager, "snapshot_download", lambda *args, **kwargs: str(snapshot))

    with pytest.raises(ModelDownloadError) as caught:
        resolve_model("small", tmp_path / "cache", lambda update: None, lambda: False)

    assert caught.value.code is ModelDownloadCode.CORRUPTION
    assert missing in caught.value.technical_detail
    assert "Clear this model" in str(caught.value)


def test_validation_requires_vocabulary(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    snapshot = _write_snapshot(tmp_path / "cache" / "snapshot")
    (snapshot / "vocabulary.json").unlink()
    monkeypatch.setattr(manager, "snapshot_download", lambda *args, **kwargs: str(snapshot))

    with pytest.raises(ModelDownloadError) as caught:
        resolve_model("small", tmp_path / "cache", lambda update: None, lambda: False)

    assert caught.value.code is ModelDownloadCode.CORRUPTION
    assert "vocabulary.json or vocabulary.txt" in caught.value.technical_detail


def _http_error(status_code: int) -> HfHubHTTPError:
    request = httpx.Request("GET", "https://huggingface.co/model")
    response = httpx.Response(status_code, request=request)
    return HfHubHTTPError(f"synthetic HTTP {status_code}", response=response)


@pytest.mark.parametrize(
    ("failure", "expected"),
    [
        (httpx.ProxyError("synthetic proxy"), ModelDownloadCode.PROXY),
        (httpx.ReadTimeout("synthetic timeout"), ModelDownloadCode.TIMEOUT),
        (_http_error(429), ModelDownloadCode.RATE_LIMIT),
        (_http_error(401), ModelDownloadCode.AUTH),
        (httpx.ConnectError("synthetic network"), ModelDownloadCode.NETWORK),
        (OSError(28, "synthetic disk full"), ModelDownloadCode.DISK),
        (RuntimeError("synthetic checksum mismatch"), ModelDownloadCode.CORRUPTION),
    ],
)
def test_download_errors_are_classified(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    failure: Exception,
    expected: ModelDownloadCode,
) -> None:
    def fake_snapshot_download(*args: object, **kwargs: object) -> object:
        if kwargs.get("local_files_only"):
            return _cache_miss()
        raise failure

    monkeypatch.setattr(manager, "snapshot_download", fake_snapshot_download)

    with pytest.raises(ModelDownloadError) as caught:
        resolve_model("large-v3", tmp_path / "cache", lambda update: None, lambda: False)

    assert caught.value.code is expected
    assert type(failure).__name__ in caught.value.technical_detail
    assert str(caught.value)


def test_disk_preflight_stops_before_download(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    calls = 0

    def fake_snapshot_download(*args: object, **kwargs: object) -> object:
        nonlocal calls
        calls += 1
        if kwargs.get("local_files_only"):
            return _cache_miss()
        return [SimpleNamespace(file_size=50, will_download=True, is_cached=False)]

    monkeypatch.setattr(manager, "snapshot_download", fake_snapshot_download)
    monkeypatch.setattr(manager.shutil, "disk_usage", lambda path: SimpleNamespace(free=49))

    with pytest.raises(ModelDownloadError) as caught:
        resolve_model("small", tmp_path / "cache", lambda update: None, lambda: False)

    assert caught.value.code is ModelDownloadCode.DISK
    assert calls == 2
    assert "Required 50 bytes" in caught.value.technical_detail


def test_unknown_model_is_rejected_without_hub_call(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    def unexpected_call(*args: object, **kwargs: object) -> object:
        pytest.fail("snapshot_download should not be called")

    monkeypatch.setattr(manager, "snapshot_download", unexpected_call)
    with pytest.raises(ModelDownloadError) as caught:
        resolve_model("turbo", tmp_path / "cache", lambda update: None, lambda: False)

    assert caught.value.code is ModelDownloadCode.INVALID_MODEL
