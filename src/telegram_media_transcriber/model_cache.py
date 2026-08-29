from __future__ import annotations

from pathlib import Path

from telegram_media_transcriber.model_errors import ModelDownloadCode, ModelDownloadError

REQUIRED_FILES = ("config.json", "model.bin", "tokenizer.json")
VOCABULARY_FILES = ("vocabulary.json", "vocabulary.txt")


def require_cache_containment(path: Path, cache_directory: Path) -> Path:
    resolved_cache = cache_directory.resolve()
    resolved_path = path.resolve()
    try:
        resolved_path.relative_to(resolved_cache)
    except ValueError as exc:
        raise ModelDownloadError(
            ModelDownloadCode.CORRUPTION,
            "The model cache points outside the selected cache folder. Choose a safe local cache folder and retry.",
            f"Resolved path {resolved_path} is outside cache root {resolved_cache}",
        ) from exc
    return resolved_path


def validate_snapshot(snapshot_path: Path, cache_directory: Path) -> None:
    problems = [
        name
        for name in REQUIRED_FILES
        if not _is_non_empty_contained_file(snapshot_path / name, cache_directory)
    ]
    if not any(
        _is_non_empty_contained_file(snapshot_path / name, cache_directory)
        for name in VOCABULARY_FILES
    ):
        problems.append("vocabulary.json or vocabulary.txt")
    if problems:
        missing = ", ".join(problems)
        raise ModelDownloadError(
            ModelDownloadCode.CORRUPTION,
            "The model cache is incomplete or damaged. Clear this model from the cache and retry.",
            f"Snapshot {snapshot_path} has missing or empty required files: {missing}",
        )


def snapshot_stats(snapshot_path: Path) -> tuple[int, int]:
    files = [snapshot_path / name for name in REQUIRED_FILES]
    files.extend(
        snapshot_path / name
        for name in VOCABULARY_FILES
        if _is_non_empty_file(snapshot_path / name)
    )
    return sum(path.stat().st_size for path in files), len(files)


def _is_non_empty_contained_file(path: Path, cache_directory: Path) -> bool:
    try:
        resolved = require_cache_containment(path, cache_directory)
        return resolved.is_file() and resolved.stat().st_size > 0
    except (ModelDownloadError, OSError):
        return False


def _is_non_empty_file(path: Path) -> bool:
    try:
        return path.is_file() and path.stat().st_size > 0
    except OSError:
        return False
