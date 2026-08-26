from __future__ import annotations

import json
from pathlib import Path

import pytest


@pytest.fixture
def telegram_export(tmp_path: Path) -> Path:
    root = tmp_path / "SyntheticExport"
    (root / "voice_messages").mkdir(parents=True)
    (root / "video_files").mkdir()
    (root / "voice_messages" / "voice_1.ogg").write_bytes(b"ok-one")
    (root / "voice_messages" / "voice_2.ogg").write_bytes(b"fail-once")
    (root / "video_files" / "clip.mp4").write_bytes(b"video")
    document = {
        "name": "Synthetic chat",
        "messages": [
            {"id": 1, "type": "message", "text": "Before context"},
            {
                "id": 2,
                "type": "message",
                "date": "synthetic-date-a",
                "from": "Participant A",
                "from_id": "user-a",
                "media_type": "voice_message",
                "file": "voice_messages/voice_1.ogg",
                "duration_seconds": 12,
                "text": "",
            },
            {
                "id": 3,
                "type": "message",
                "date": "synthetic-date-b",
                "from": "Participant B",
                "from_id": "user-b",
                "media_type": "voice_message",
                "file": "voice_messages/voice_2.ogg",
                "duration_seconds": 8,
                "text": "",
            },
            {
                "id": 4,
                "type": "message",
                "media_type": "video_file",
                "file": "video_files/clip.mp4",
                "duration_seconds": 4,
                "text": "",
            },
            {
                "id": 5,
                "type": "message",
                "media_type": "audio_file",
                "file": "music/song.mp3",
                "text": "",
            },
            {"id": 6, "type": "message", "text": [{"type": "plain", "text": "After context"}]},
        ],
    }
    (root / "result.json").write_text(json.dumps(document), encoding="utf-8")
    return root
