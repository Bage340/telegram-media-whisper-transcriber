from __future__ import annotations

import hashlib
import json
import os
import shutil
import tempfile
import uuid
import zipfile
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

from telegram_media_transcriber.app_paths import AppPaths
from telegram_media_transcriber.domain import InputAnalysis, MediaKind, MediaMessage
from telegram_media_transcriber.errors import InputValidationError, MediaResolutionError
from telegram_media_transcriber.safe_paths import (
    MAX_RESULT_JSON_BYTES,
    MAX_SINGLE_FILE_BYTES,
    ZipEntry,
    find_result_json,
    inspect_zip,
    is_link_or_junction,
    normalize_relative_path,
    resolve_export_reference,
    resolve_folder_member,
)
from telegram_media_transcriber.telegram_parser import decode_result_json, parse_export


@dataclass(frozen=True, slots=True)
class InputPackage:
    source_path: Path
    is_zip: bool
    result_json_path: str
    available_paths: frozenset[str]
    zip_entries: dict[str, ZipEntry]
    messages: tuple[MediaMessage, ...]
    fingerprint: str

    def resolve_media(self, message: MediaMessage) -> str:
        return resolve_export_reference(
            message.relative_path,
            self.result_json_path,
            set(self.available_paths),
        )

    @contextmanager
    def materialize(self, message: MediaMessage) -> Iterator[Path]:
        resolved = self.resolve_media(message)
        if not self.is_zip:
            yield resolve_folder_member(self.source_path, resolved)
            return
        entry = self.zip_entries[resolved]
        temp_root = AppPaths.discover().cache_dir / "temporary-media"
        temp_root.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="job-", dir=temp_root) as temporary:
            suffix = PurePosixPath(resolved).suffix[:16]
            target = Path(temporary) / f"{uuid.uuid4().hex}{suffix}"
            try:
                with (
                    zipfile.ZipFile(self.source_path) as archive,
                    archive.open(entry.original_name) as source,
                    target.open("xb") as destination,
                ):
                    shutil.copyfileobj(source, destination, length=1024 * 1024)
                if target.stat().st_size != entry.size or entry.size > MAX_SINGLE_FILE_BYTES:
                    raise MediaResolutionError("Extracted media size does not match the ZIP index.")
                yield target
            except (OSError, zipfile.BadZipFile, RuntimeError) as exc:
                raise MediaResolutionError(f"Media extraction failed: {exc}") from exc


def _read_zip_result(source: Path, result_path: str, entries: dict[str, ZipEntry]) -> bytes:
    entry = entries[result_path]
    if entry.size > MAX_RESULT_JSON_BYTES:
        raise InputValidationError("result.json exceeds the supported size limit.")
    with zipfile.ZipFile(source) as archive:
        return archive.read(entry.original_name)


def _scan_folder(root: Path) -> dict[str, Path]:
    if not root.is_dir():
        raise InputValidationError("The selected export folder does not exist.")
    root_resolved = root.resolve(strict=True)
    files: dict[str, Path] = {}
    folded: set[str] = set()
    for current_root, directory_names, file_names in os.walk(root_resolved, followlinks=False):
        current = Path(current_root)
        directory_names[:] = [
            name for name in directory_names if not is_link_or_junction(current / name)
        ]
        for name in file_names:
            candidate = current / name
            if is_link_or_junction(candidate) or not candidate.is_file():
                continue
            relative = candidate.relative_to(root_resolved).as_posix()
            normalized = normalize_relative_path(relative)
            key = normalized.casefold()
            if key in folded:
                raise InputValidationError(
                    f"The folder contains duplicate normalized paths: {normalized}"
                )
            folded.add(key)
            files[normalized] = candidate
    return files


def _zip_fingerprint(result_payload: bytes, entries: dict[str, ZipEntry]) -> str:
    digest = hashlib.sha256(result_payload)
    for path, entry in sorted(entries.items()):
        digest.update(path.encode("utf-8"))
        digest.update(f":{entry.size}:{entry.crc}".encode())
    return digest.hexdigest()


def _folder_fingerprint(result_payload: bytes, files: dict[str, Path]) -> str:
    digest = hashlib.sha256(result_payload)
    for path, file_path in sorted(files.items()):
        stat = file_path.stat()
        digest.update(path.encode("utf-8"))
        digest.update(f":{stat.st_size}:{stat.st_mtime_ns}".encode())
    return digest.hexdigest()


def analyze_input(
    source: Path,
    *,
    context_before: int = 2,
    context_after: int = 2,
) -> tuple[InputPackage, InputAnalysis]:
    source = source.expanduser().resolve(strict=False)
    if source.is_file() and source.suffix.casefold() == ".zip":
        entries = inspect_zip(source)
        result_path = find_result_json(list(entries))
        payload = _read_zip_result(source, result_path, entries)
        fingerprint = _zip_fingerprint(payload, entries)
        available = frozenset(entries)
        zip_entries = entries
        source_size = source.stat().st_size
        is_zip = True
    elif source.is_dir():
        files = _scan_folder(source)
        result_path = find_result_json(list(files))
        result_file = files[result_path]
        if result_file.stat().st_size > MAX_RESULT_JSON_BYTES:
            raise InputValidationError("result.json exceeds the supported size limit.")
        payload = result_file.read_bytes()
        fingerprint = _folder_fingerprint(payload, files)
        available = frozenset(files)
        zip_entries = {}
        source_size = sum(path.stat().st_size for path in files.values())
        is_zip = False
    else:
        raise InputValidationError("Select a Telegram ZIP export or an extracted export folder.")
    parsed = parse_export(
        decode_result_json(payload),
        context_before=context_before,
        context_after=context_after,
    )
    counts = dict.fromkeys(MediaKind, 0)
    duration = 0.0
    for message in parsed.messages:
        counts[message.media_kind] += 1
        duration += message.duration_seconds or 0.0
    package = InputPackage(
        source,
        is_zip,
        result_path,
        available,
        zip_entries,
        parsed.messages,
        fingerprint,
    )
    analysis = InputAnalysis(
        source_name=source.name,
        source_path=source,
        source_size_bytes=source_size,
        result_json_found=True,
        message_count=parsed.total_messages,
        voice_count=counts[MediaKind.VOICE],
        video_message_count=counts[MediaKind.VIDEO_MESSAGE],
        video_count=counts[MediaKind.VIDEO],
        approximate_duration_seconds=duration,
        skipped_count=parsed.skipped_attachments,
        candidate_count=len(parsed.messages),
        fingerprint=fingerprint,
    )
    return package, analysis


def default_output_directory(source: Path) -> Path:
    name = source.stem if source.is_file() else source.name
    safe_name = "".join(
        character if character.isalnum() or character in "-_" else "_" for character in name
    )
    safe_name = safe_name.strip("_.") or "TelegramExport"
    return source.parent / f"{safe_name}_MEDIA_TRANSCRIPTS"


def package_summary_json(analysis: InputAnalysis) -> str:
    return json.dumps(
        {
            "source_name": analysis.source_name,
            "message_count": analysis.message_count,
            "candidate_count": analysis.candidate_count,
            "skipped_count": analysis.skipped_count,
        },
        ensure_ascii=False,
    )
