from __future__ import annotations

import logging
import sys

from PySide6.QtWidgets import QApplication

from telegram_media_transcriber.diagnostics import (
    configure_logging,
    install_exception_logging,
    log_environment,
)
from telegram_media_transcriber.gui.main_window import MainWindow
from telegram_media_transcriber.gui.styles import apply_theme
from telegram_media_transcriber.settings_store import SettingsStore
from telegram_media_transcriber.system_info import detect_hardware

LOGGER = logging.getLogger(__name__)


def main() -> int:
    settings_store = SettingsStore()
    settings = settings_store.load()
    log_file = configure_logging(settings.log_level)
    install_exception_logging()
    app = QApplication(sys.argv)
    app.setApplicationName("Telegram Media Whisper Transcriber")
    app.setOrganizationName("TelegramMediaTranscriber")
    app.setStyle("Fusion")
    apply_theme(app, settings.theme)
    window = MainWindow(settings_store, settings, log_file)
    window.show()
    LOGGER.info("Application started")
    return app.exec()


def log_startup_environment() -> None:
    """Log the environment for non-GUI diagnostic entry points."""
    log_environment(LOGGER, detect_hardware())
