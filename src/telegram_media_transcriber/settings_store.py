from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from telegram_media_transcriber.app_paths import AppPaths
from telegram_media_transcriber.checkpoint import atomic_write_json
from telegram_media_transcriber.domain import (
    AppSettings,
    DeviceChoice,
    InterfaceLanguageChoice,
    LanguageChoice,
    ModelChoice,
    ThemeChoice,
)


class SettingsStore:
    def __init__(self, path: Path | None = None) -> None:
        self.path = path or (AppPaths.discover().config_dir / "settings.json")

    def load(self) -> AppSettings:
        if not self.path.exists():
            return AppSettings(cache_directory=str(AppPaths.discover().model_cache_dir))
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return AppSettings(cache_directory=str(AppPaths.discover().model_cache_dir))
        return settings_from_dict(data if isinstance(data, dict) else {})

    def save(self, settings: AppSettings) -> None:
        atomic_write_json(self.path, settings.to_dict())


def settings_from_dict(data: dict[str, Any]) -> AppSettings:
    defaults = AppSettings(cache_directory=str(AppPaths.discover().model_cache_dir))

    def enum_value(enum_type: type[Any], key: str, default: Any) -> Any:
        try:
            return enum_type(data.get(key, default.value))
        except (ValueError, TypeError):
            return default

    def limited_int(key: str, default: int, minimum: int, maximum: int) -> int:
        value = data.get(key, default)
        return value if isinstance(value, int) and minimum <= value <= maximum else default

    return AppSettings(
        device=enum_value(DeviceChoice, "device", defaults.device),
        model=enum_value(ModelChoice, "model", defaults.model),
        language=enum_value(LanguageChoice, "language", defaults.language),
        interface_language=enum_value(
            InterfaceLanguageChoice,
            "interface_language",
            defaults.interface_language,
        ),
        theme=enum_value(ThemeChoice, "theme", defaults.theme),
        output_directory=str(data.get("output_directory", "")),
        cache_directory=str(data.get("cache_directory") or defaults.cache_directory),
        log_level=str(data.get("log_level", "INFO")).upper()
        if str(data.get("log_level", "INFO")).upper() in {"DEBUG", "INFO", "WARNING", "ERROR"}
        else "INFO",
        cpu_threads=limited_int("cpu_threads", 0, 0, 256),
        compute_type=str(data.get("compute_type", "auto")),
        open_result_when_done=bool(data.get("open_result_when_done", True)),
        include_context=bool(data.get("include_context", True)),
        context_before=limited_int("context_before", 2, 0, 20),
        context_after=limited_int("context_after", 2, 0, 20),
    )
