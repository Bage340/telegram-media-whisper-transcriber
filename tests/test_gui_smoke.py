from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication

from telegram_media_transcriber.domain import AppSettings, ModelChoice
from telegram_media_transcriber.gui.main_window import MainWindow
from telegram_media_transcriber.settings_store import SettingsStore


def test_main_window_constructs_and_preserves_enum_settings(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(MainWindow, "_start_hardware_detection", lambda self: None)
    app = QApplication.instance() or QApplication([])
    settings = AppSettings(model=ModelChoice.MEDIUM)
    window = MainWindow(
        SettingsStore(tmp_path / "settings.json"),
        settings,
        tmp_path / "application.log",
    )
    app.processEvents()
    assert window.settings.model == ModelChoice.MEDIUM
    assert "medium" in window.model_help.text().casefold()
    window.close()
