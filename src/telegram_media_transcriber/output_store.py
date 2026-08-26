from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from telegram_media_transcriber.checkpoint import atomic_write_json, atomic_write_text, media_key
from telegram_media_transcriber.domain import FailureRecord, SessionState, TranscriptRecord

OUTPUT_SCHEMA_VERSION = 1


class OutputStore:
    def __init__(self, output_directory: Path, *, resume: bool = False) -> None:
        self.output_directory = output_directory
        self.transcripts_path = output_directory / "transcripts.json"
        self.markdown_path = output_directory / "transcripts.md"
        self.errors_path = output_directory / "errors.json"
        self.session_path = output_directory / "session.json"
        self._records: dict[str, dict[str, Any]] = {}
        self._errors: dict[str, dict[str, Any]] = {}
        output_directory.mkdir(parents=True, exist_ok=True)
        if resume:
            self._load_existing()

    def _load_existing(self) -> None:
        if self.transcripts_path.exists():
            try:
                data = json.loads(self.transcripts_path.read_text(encoding="utf-8"))
                records = data.get("transcripts", []) if isinstance(data, dict) else []
                for record in records:
                    if (
                        isinstance(record, dict)
                        and "message_id" in record
                        and "relative_path" in record
                    ):
                        key = media_key(
                            record["message_id"],
                            str(record["relative_path"]),
                            str(record.get("chat_id", "")),
                        )
                        self._records[key] = record
            except (OSError, json.JSONDecodeError):
                self._records = {}
        if self.errors_path.exists():
            try:
                data = json.loads(self.errors_path.read_text(encoding="utf-8"))
                errors = data.get("errors", []) if isinstance(data, dict) else []
                for error in errors:
                    if (
                        isinstance(error, dict)
                        and "message_id" in error
                        and "relative_path" in error
                    ):
                        key = media_key(
                            error["message_id"],
                            str(error["relative_path"]),
                            str(error.get("chat_id", "")),
                        )
                        self._errors[key] = error
            except (OSError, json.JSONDecodeError):
                self._errors = {}

    @property
    def record_count(self) -> int:
        return len(self._records)

    @property
    def error_count(self) -> int:
        return len(self._errors)

    def add_transcript(self, record: TranscriptRecord) -> None:
        key = media_key(record.message_id, record.relative_path, record.chat_id)
        self._records[key] = record.to_dict()
        self._errors.pop(key, None)
        self._write_transcripts()

    def add_failure(self, failure: FailureRecord) -> None:
        key = media_key(failure.message_id, failure.relative_path, failure.chat_id)
        self._errors[key] = failure.to_dict()
        atomic_write_json(
            self.errors_path,
            {
                "schema_version": OUTPUT_SCHEMA_VERSION,
                "errors": list(self._errors.values()),
            },
        )

    def write_session(self, session: SessionState) -> None:
        atomic_write_json(self.session_path, session.to_dict())

    def finalize(self) -> None:
        self._write_transcripts()
        atomic_write_json(
            self.errors_path,
            {
                "schema_version": OUTPUT_SCHEMA_VERSION,
                "errors": list(self._errors.values()),
            },
        )

    def _write_transcripts(self) -> None:
        records = list(self._records.values())
        atomic_write_json(
            self.transcripts_path,
            {"schema_version": OUTPUT_SCHEMA_VERSION, "transcripts": records},
        )
        atomic_write_text(self.markdown_path, _render_markdown(records))


def _render_markdown(records: list[dict[str, Any]]) -> str:
    lines = ["# Telegram media transcripts", "", f"Entries: {len(records)}", ""]
    for record in records:
        lines.extend(
            [
                f"## Message {record.get('message_id', '')}",
                "",
                f"- Date: {record.get('date', '')}",
                f"- Sender: {record.get('sender', '')}",
                f"- Sender ID: {record.get('sender_id', '')}",
                f"- Chat: {record.get('chat_name') or 'unspecified'}",
                f"- Media type: {record.get('media_type', '')}",
                f"- Media path: `{record.get('relative_path', '')}`",
                f"- Duration: {_format_duration(record.get('duration_seconds'))}",
                f"- Language: {record.get('detected_language') or 'unknown'}",
                "",
            ]
        )
        before = record.get("context_before") or []
        if before:
            lines.extend(["**Context before**", "", *[f"> {text}" for text in before], ""])
        transcript = str(record.get("text", "")).strip()
        lines.extend(["**Transcript**", "", transcript or "_No speech recognized._", ""])
        after = record.get("context_after") or []
        if after:
            lines.extend(["**Context after**", "", *[f"> {text}" for text in after], ""])
    return "\n".join(lines).rstrip() + "\n"


def _format_duration(value: Any) -> str:
    if not isinstance(value, (int, float)):
        return "unknown"
    minutes, seconds = divmod(max(0, round(value)), 60)
    hours, minutes = divmod(minutes, 60)
    if hours:
        return f"{hours:02d}:{minutes:02d}:{seconds:02d}"
    return f"{minutes:02d}:{seconds:02d}"
