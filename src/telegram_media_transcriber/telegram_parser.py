from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import PurePosixPath
from typing import Any

from telegram_media_transcriber.domain import MediaKind, MediaMessage, MessageContext
from telegram_media_transcriber.errors import InputValidationError
from telegram_media_transcriber.safe_paths import normalize_relative_path

_VIDEO_EXTENSIONS = {".mp4", ".mov", ".mkv", ".webm", ".avi", ".m4v"}
_VOICE_EXTENSIONS = {".ogg", ".oga", ".opus", ".wav", ".m4a", ".mp3", ".flac"}
_EXCLUDED_MEDIA_TYPES = {"sticker", "animation", "photo", "audio_file"}


@dataclass(frozen=True, slots=True)
class ParsedExport:
    messages: tuple[MediaMessage, ...]
    total_messages: int
    skipped_attachments: int


def decode_result_json(payload: bytes) -> dict[str, Any]:
    try:
        decoded = json.loads(payload.decode("utf-8-sig"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise InputValidationError(f"result.json is not valid UTF-8 JSON: {exc}") from exc
    if not isinstance(decoded, dict):
        raise InputValidationError("result.json does not contain a Telegram object.")
    chats = decoded.get("chats")
    has_single_chat = isinstance(decoded.get("messages"), list)
    has_chat_list = isinstance(chats, dict) and isinstance(chats.get("list"), list)
    if not has_single_chat and not has_chat_list:
        raise InputValidationError(
            "result.json contains neither a Telegram messages array nor chats.list."
        )
    return decoded


def flatten_text(value: Any) -> str:
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, list):
        pieces: list[str] = []
        for item in value:
            if isinstance(item, str):
                pieces.append(item)
            elif isinstance(item, dict) and isinstance(item.get("text"), str):
                pieces.append(item["text"])
        return "".join(pieces).strip()
    return ""


def _classify_media(message: dict[str, Any]) -> MediaKind | None:
    media_type = str(message.get("media_type", "")).casefold()
    raw_path = message.get("file")
    if not isinstance(raw_path, str) or not raw_path:
        return None
    suffix = PurePosixPath(raw_path.replace("\\", "/")).suffix.casefold()
    if media_type == "voice_message" and suffix in _VOICE_EXTENSIONS:
        return MediaKind.VOICE
    if media_type == "video_message" and suffix in _VIDEO_EXTENSIONS:
        return MediaKind.VIDEO_MESSAGE
    if media_type in {"video_file", "video"} and suffix in _VIDEO_EXTENSIONS:
        return MediaKind.VIDEO
    if media_type in _EXCLUDED_MEDIA_TYPES:
        return None
    return None


def _context_texts(
    messages: list[dict[str, Any]], index: int, before_count: int, after_count: int
) -> MessageContext:
    before: list[str] = []
    for prior in reversed(messages[:index]):
        text = flatten_text(prior.get("text"))
        if text:
            before.append(text)
        if len(before) == before_count:
            break
    before.reverse()
    after: list[str] = []
    for following in messages[index + 1 :]:
        text = flatten_text(following.get("text"))
        if text:
            after.append(text)
        if len(after) == after_count:
            break
    return MessageContext(tuple(before), tuple(after))


def parse_export(
    document: dict[str, Any], *, context_before: int = 2, context_after: int = 2
) -> ParsedExport:
    parsed: list[MediaMessage] = []
    attachment_count = 0
    total_messages = 0
    for chat_name, chat_id, messages in _message_groups(document):
        total_messages += len(messages)
        for index, message in enumerate(messages):
            raw_path = message.get("file")
            if isinstance(raw_path, str) and raw_path:
                attachment_count += 1
            kind = _classify_media(message)
            if kind is None:
                continue
            normalized_path = normalize_relative_path(str(raw_path))
            duration_value = message.get("duration_seconds")
            duration = float(duration_value) if isinstance(duration_value, (int, float)) else None
            message_id = message.get("id", f"index-{index}")
            sender = str(message.get("from") or message.get("actor") or "Unknown sender")
            sender_id = str(message.get("from_id") or message.get("actor_id") or "")
            parsed.append(
                MediaMessage(
                    message_id=message_id,
                    date=str(message.get("date", "")),
                    sender=sender,
                    sender_id=sender_id,
                    media_kind=kind,
                    relative_path=normalized_path,
                    duration_seconds=duration,
                    context=_context_texts(messages, index, context_before, context_after),
                    chat_name=chat_name,
                    chat_id=chat_id,
                )
            )
    return ParsedExport(tuple(parsed), total_messages, max(0, attachment_count - len(parsed)))


def _message_groups(document: dict[str, Any]) -> list[tuple[str, str, list[dict[str, Any]]]]:
    raw_messages = document.get("messages")
    if isinstance(raw_messages, list):
        messages = [item for item in raw_messages if isinstance(item, dict)]
        return [(str(document.get("name", "")), str(document.get("id", "")), messages)]
    chats = document.get("chats")
    raw_chat_list = chats.get("list") if isinstance(chats, dict) else None
    if not isinstance(raw_chat_list, list):
        raise InputValidationError("The Telegram export has no supported messages collection.")
    groups: list[tuple[str, str, list[dict[str, Any]]]] = []
    for chat in raw_chat_list:
        if not isinstance(chat, dict) or not isinstance(chat.get("messages"), list):
            continue
        messages = [item for item in chat["messages"] if isinstance(item, dict)]
        groups.append((str(chat.get("name", "")), str(chat.get("id", "")), messages))
    if not groups:
        raise InputValidationError("The Telegram chats.list collection contains no messages.")
    return groups
