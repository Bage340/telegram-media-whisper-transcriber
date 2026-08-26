from __future__ import annotations

import json
import os
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from telegram_media_transcriber.errors import CheckpointMismatchError

CHECKPOINT_VERSION = 1


def atomic_write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        with temporary.open("x", encoding="utf-8", newline="\n") as handle:
            json.dump(payload, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def atomic_write_text(path: Path, value: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        with temporary.open("x", encoding="utf-8", newline="\n") as handle:
            handle.write(value)
            handle.flush()
            os.fsync(handle.fileno())
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def media_key(message_id: int | str, relative_path: str, chat_id: str = "") -> str:
    import hashlib

    value = f"{chat_id}\x00{message_id!s}\x00{relative_path}".encode()
    return hashlib.sha256(value).hexdigest()


@dataclass(slots=True)
class Checkpoint:
    source_fingerprint: str
    parameters: dict[str, Any]
    completed_keys: set[str]

    @classmethod
    def create(cls, source_fingerprint: str, parameters: dict[str, Any]) -> Checkpoint:
        return cls(source_fingerprint, parameters, set())

    @classmethod
    def load(cls, path: Path) -> Checkpoint:
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise CheckpointMismatchError(f"The checkpoint cannot be read: {exc}") from exc
        if data.get("version") != CHECKPOINT_VERSION:
            raise CheckpointMismatchError("The checkpoint version is not supported.")
        fingerprint = data.get("source_fingerprint")
        parameters = data.get("parameters")
        completed = data.get("completed_keys")
        if (
            not isinstance(fingerprint, str)
            or not isinstance(parameters, dict)
            or not isinstance(completed, list)
        ):
            raise CheckpointMismatchError("The checkpoint structure is invalid.")
        if not all(isinstance(item, str) for item in completed):
            raise CheckpointMismatchError("The checkpoint contains invalid completion keys.")
        return cls(fingerprint, parameters, set(completed))

    def validate(self, source_fingerprint: str, parameters: dict[str, Any]) -> None:
        if self.source_fingerprint != source_fingerprint:
            raise CheckpointMismatchError("The checkpoint belongs to a different export revision.")
        if self.parameters != parameters:
            raise CheckpointMismatchError("Recognition settings differ from the saved checkpoint.")

    def save(self, path: Path) -> None:
        atomic_write_json(
            path,
            {
                "version": CHECKPOINT_VERSION,
                "source_fingerprint": self.source_fingerprint,
                "parameters": self.parameters,
                "completed_keys": sorted(self.completed_keys),
            },
        )
