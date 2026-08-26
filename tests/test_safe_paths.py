from __future__ import annotations

import json
import zipfile
from pathlib import Path

import pytest

from telegram_media_transcriber.errors import InputValidationError, MediaResolutionError
from telegram_media_transcriber.input_package import analyze_input
from telegram_media_transcriber.safe_paths import (
    inspect_zip,
    normalize_relative_path,
    resolve_export_reference,
)


@pytest.mark.parametrize(
    "unsafe",
    ["../secret", "/absolute/file", "C:/drive/file", "\\\\server\\share", "a/../../b", "a\x00b"],
)
def test_unsafe_paths_are_rejected(unsafe: str) -> None:
    with pytest.raises(InputValidationError):
        normalize_relative_path(unsafe)


def test_resolver_rejects_ambiguous_and_missing_paths() -> None:
    available = {"media/item.ogg", "export/media/item.ogg"}
    with pytest.raises(MediaResolutionError, match="ambiguous"):
        resolve_export_reference("media/item.ogg", "export/result.json", available)
    with pytest.raises(MediaResolutionError, match="missing"):
        resolve_export_reference("media/other.ogg", "export/result.json", available)


def test_zip_duplicate_normalized_paths_are_rejected(tmp_path: Path) -> None:
    archive_path = tmp_path / "duplicate.zip"
    with zipfile.ZipFile(archive_path, "w") as archive:
        archive.writestr("result.json", json.dumps({"messages": []}))
        archive.writestr("Voice/Item.ogg", b"a")
        archive.writestr("voice/item.ogg", b"b")
    with pytest.raises(InputValidationError, match="duplicate normalized"):
        inspect_zip(archive_path)


def test_zip_is_analyzed_without_full_extraction(tmp_path: Path) -> None:
    archive_path = tmp_path / "export.zip"
    document = {
        "messages": [
            {
                "id": 1,
                "media_type": "voice_message",
                "file": "voice/item.ogg",
                "duration_seconds": 2,
            }
        ]
    }
    with zipfile.ZipFile(archive_path, "w") as archive:
        archive.writestr("nested/result.json", json.dumps(document))
        archive.writestr("nested/voice/item.ogg", b"synthetic media")
    package, analysis = analyze_input(archive_path)
    assert analysis.voice_count == 1
    with package.materialize(package.messages[0]) as media_path:
        assert media_path.read_bytes() == b"synthetic media"
        assert not str(media_path).startswith(str(tmp_path))
    assert not media_path.exists()


def test_multiple_result_json_files_are_rejected(tmp_path: Path) -> None:
    archive_path = tmp_path / "multiple.zip"
    with zipfile.ZipFile(archive_path, "w") as archive:
        archive.writestr("one/result.json", '{"messages": []}')
        archive.writestr("two/result.json", '{"messages": []}')
    with pytest.raises(InputValidationError, match="Multiple"):
        analyze_input(archive_path)


def test_missing_folder_media_is_reported(telegram_export: Path) -> None:
    package, _ = analyze_input(telegram_export)
    missing = package.messages[0]
    (telegram_export / missing.relative_path).unlink()
    with pytest.raises(MediaResolutionError, match="missing"), package.materialize(missing):
        pass
