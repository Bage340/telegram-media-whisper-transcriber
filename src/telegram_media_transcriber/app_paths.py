from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from platformdirs import user_cache_path, user_config_path, user_log_path

APP_NAME = "TelegramMediaTranscriber"
APP_AUTHOR = "TelegramMediaTranscriber"


@dataclass(frozen=True, slots=True)
class AppPaths:
    config_dir: Path
    cache_dir: Path
    model_cache_dir: Path
    log_dir: Path

    @classmethod
    def discover(cls) -> AppPaths:
        config = Path(user_config_path(APP_NAME, APP_AUTHOR, ensure_exists=True))
        cache = Path(user_cache_path(APP_NAME, APP_AUTHOR, ensure_exists=True))
        logs = Path(user_log_path(APP_NAME, APP_AUTHOR, ensure_exists=True))
        models = cache / "models"
        models.mkdir(parents=True, exist_ok=True)
        return cls(config, cache, models, logs)
