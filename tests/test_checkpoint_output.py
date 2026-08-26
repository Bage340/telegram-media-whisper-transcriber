from __future__ import annotations

import json
from pathlib import Path

import pytest

from telegram_media_transcriber.checkpoint import Checkpoint
from telegram_media_transcriber.domain import TranscriptRecord
from telegram_media_transcriber.errors import CheckpointMismatchError
from telegram_media_transcriber.output_store import OutputStore


def test_checkpoint_round_trip_and_parameter_validation(tmp_path: Path) -> None:
    path = tmp_path / "checkpoint.json"
    checkpoint = Checkpoint.create("fingerprint", {"model": "medium"})
    checkpoint.completed_keys.add("completed-key")
    checkpoint.save(path)
    loaded = Checkpoint.load(path)
    loaded.validate("fingerprint", {"model": "medium"})
    assert loaded.completed_keys == {"completed-key"}
    with pytest.raises(CheckpointMismatchError):
        loaded.validate("different", {"model": "medium"})


def test_json_is_source_and_markdown_contains_context(tmp_path: Path) -> None:
    store = OutputStore(tmp_path)
    store.add_transcript(
        TranscriptRecord(
            message_id="synthetic-id",
            date="synthetic-date",
            sender="Participant",
            sender_id="user-x",
            media_type="voice_message",
            relative_path="voice/item.ogg",
            duration_seconds=65,
            text="Recognized words",
            detected_language="en",
            language_probability=0.9,
            context_before=("Before",),
            context_after=("After",),
            processing_seconds=1.2,
        )
    )
    data = json.loads((tmp_path / "transcripts.json").read_text(encoding="utf-8"))
    markdown = (tmp_path / "transcripts.md").read_text(encoding="utf-8")
    assert data["schema_version"] == 1
    assert data["transcripts"][0]["text"] == "Recognized words"
    assert "Context before" in markdown
    assert "01:05" in markdown
