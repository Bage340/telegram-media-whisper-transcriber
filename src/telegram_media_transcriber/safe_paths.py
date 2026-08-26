from __future__ import annotations

import re
import zipfile
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

from telegram_media_transcriber.errors import InputValidationError, MediaResolutionError

_DRIVE_PREFIX = re.compile(r"^[A-Za-z]:")
MAX_ARCHIVE_ENTRIES = 50_000
MAX_ARCHIVE_BYTES = 20 * 1024**3
MAX_SINGLE_FILE_BYTES = 4 * 1024**3
MAX_RESULT_JSON_BYTES = 256 * 1024**2
MAX_COMPRESSION_RATIO = 1_000


def normalize_relative_path(raw_path: str) -> str:
    if not isinstance(raw_path, str) or not raw_path.strip():
        raise InputValidationError("A referenced path is empty.")
    if "\x00" in raw_path:
        raise InputValidationError("A referenced path contains a null byte.")
    unified = raw_path.replace("\\", "/")
    if unified.startswith(("/", "//")) or _DRIVE_PREFIX.match(unified):
        raise InputValidationError("Absolute, UNC, and drive-qualified paths are not allowed.")
    parts: list[str] = []
    for part in PurePosixPath(unified).parts:
        if part in ("", "."):
            continue
        if part == "..":
            raise InputValidationError("Parent-directory traversal is not allowed.")
        if ":" in part:
            raise InputValidationError("Colon characters are not allowed in export paths.")
        parts.append(part)
    if not parts:
        raise InputValidationError("A referenced path resolves to an empty path.")
    return PurePosixPath(*parts).as_posix()


@dataclass(frozen=True, slots=True)
class ZipEntry:
    normalized_path: str
    original_name: str
    size: int
    compressed_size: int
    crc: int


def inspect_zip(archive_path: Path) -> dict[str, ZipEntry]:
    try:
        with zipfile.ZipFile(archive_path) as archive:
            infos = archive.infolist()
            if len(infos) > MAX_ARCHIVE_ENTRIES:
                raise InputValidationError("The archive contains too many entries.")
            entries: dict[str, ZipEntry] = {}
            seen_casefolded: set[str] = set()
            total_size = 0
            for info in infos:
                normalized = normalize_relative_path(info.filename)
                if info.is_dir():
                    continue
                folded = normalized.casefold()
                if folded in seen_casefolded:
                    raise InputValidationError(
                        f"The archive contains duplicate normalized paths: {normalized}"
                    )
                if info.flag_bits & 0x1:
                    raise InputValidationError("Encrypted ZIP entries are not supported.")
                if info.file_size > MAX_SINGLE_FILE_BYTES:
                    raise InputValidationError(f"An archive entry is too large: {normalized}")
                if info.file_size and info.compress_size == 0:
                    raise InputValidationError("The archive contains an invalid compressed entry.")
                if (
                    info.compress_size
                    and info.file_size / info.compress_size > MAX_COMPRESSION_RATIO
                ):
                    raise InputValidationError(
                        "The archive compression ratio exceeds the safety limit."
                    )
                total_size += info.file_size
                if total_size > MAX_ARCHIVE_BYTES:
                    raise InputValidationError("The expanded archive exceeds the safety limit.")
                seen_casefolded.add(folded)
                entries[normalized] = ZipEntry(
                    normalized,
                    info.filename,
                    info.file_size,
                    info.compress_size,
                    info.CRC,
                )
            return entries
    except (zipfile.BadZipFile, OSError) as exc:
        raise InputValidationError(f"The selected ZIP archive cannot be read: {exc}") from exc


def find_result_json(paths: list[str]) -> str:
    matches = [path for path in paths if PurePosixPath(path).name.casefold() == "result.json"]
    if not matches:
        raise InputValidationError("No result.json was found in the selected Telegram export.")
    if len(matches) > 1:
        raise InputValidationError(
            "Multiple result.json files were found; select one export at a time."
        )
    return matches[0]


def resolve_export_reference(
    reference: str,
    result_json_path: str,
    available_paths: set[str],
) -> str:
    normalized = normalize_relative_path(reference)
    result_parent = PurePosixPath(result_json_path).parent
    candidates = {normalized}
    if result_parent != PurePosixPath("."):
        candidates.add((result_parent / normalized).as_posix())
    matches = sorted(candidate for candidate in candidates if candidate in available_paths)
    if len(matches) > 1:
        raise MediaResolutionError(f"Media path is ambiguous: {normalized}")
    if not matches:
        raise MediaResolutionError(f"Referenced media file is missing: {normalized}")
    return matches[0]


def resolve_folder_member(root: Path, relative_path: str) -> Path:
    root_resolved = root.resolve(strict=True)
    unresolved = root_resolved.joinpath(*PurePosixPath(relative_path).parts)
    for parent in (unresolved, *unresolved.parents):
        if parent == root_resolved.parent:
            break
        if is_link_or_junction(parent):
            raise MediaResolutionError("Linked or junction media paths are not supported.")
    candidate = unresolved.resolve(strict=False)
    try:
        candidate.relative_to(root_resolved)
    except ValueError as exc:
        raise MediaResolutionError("A media path escapes the selected export folder.") from exc
    if not candidate.is_file() or candidate.is_symlink():
        raise MediaResolutionError(f"Referenced media file is missing: {relative_path}")
    return candidate


def is_link_or_junction(path: Path) -> bool:
    if path.is_symlink():
        return True
    is_junction = getattr(path, "is_junction", None)
    return bool(is_junction and is_junction())
