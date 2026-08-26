from __future__ import annotations

from telegram_media_transcriber.domain import MediaKind
from telegram_media_transcriber.telegram_parser import (
    decode_result_json,
    flatten_text,
    parse_export,
)


def test_parse_export_filters_media_and_collects_context() -> None:
    document = {
        "messages": [
            {"id": "a", "text": "Earlier text"},
            {
                "id": "voice",
                "from": "Participant",
                "media_type": "voice_message",
                "file": "voice_messages/item.ogg",
                "duration_seconds": 3,
                "text": "",
            },
            {"id": "music", "media_type": "audio_file", "file": "files/music.mp3"},
            {"id": "sticker", "media_type": "sticker", "file": "stickers/item.webp"},
            {"id": "later", "text": [{"type": "plain", "text": "Later text"}]},
        ]
    }
    parsed = parse_export(document, context_before=1, context_after=1)
    assert parsed.total_messages == 5
    assert parsed.skipped_attachments == 2
    assert len(parsed.messages) == 1
    item = parsed.messages[0]
    assert item.media_kind == MediaKind.VOICE
    assert item.context.before == ("Earlier text",)
    assert item.context.after == ("Later text",)


def test_flatten_text_and_utf8_bom_decode() -> None:
    payload = '\ufeff{"messages": []}'.encode()
    assert decode_result_json(payload)["messages"] == []
    assert flatten_text(["A", {"text": "B"}, {"type": "link", "text": "C"}]) == "ABC"


def test_multi_chat_export_preserves_chat_identity_and_context_boundaries() -> None:
    document = {
        "chats": {
            "list": [
                {
                    "id": "chat-a",
                    "name": "First synthetic chat",
                    "messages": [
                        {"id": 1, "text": "First context"},
                        {
                            "id": 2,
                            "media_type": "voice_message",
                            "file": "chats/chat-a/voice.ogg",
                        },
                    ],
                },
                {
                    "id": "chat-b",
                    "name": "Second synthetic chat",
                    "messages": [{"id": 3, "text": "Must not leak into first chat"}],
                },
            ]
        }
    }
    parsed = parse_export(decode_result_json(json_bytes(document)), context_before=1)
    assert parsed.total_messages == 3
    assert parsed.messages[0].chat_id == "chat-a"
    assert parsed.messages[0].chat_name == "First synthetic chat"
    assert parsed.messages[0].context.before == ("First context",)


def json_bytes(value: object) -> bytes:
    import json

    return json.dumps(value).encode()
