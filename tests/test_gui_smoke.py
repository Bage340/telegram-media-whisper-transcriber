from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication

from telegram_media_transcriber.domain import (
    AppSettings,
    InterfaceLanguageChoice,
    JobStatus,
    ModelChoice,
    ProgressUpdate,
)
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


def test_russian_interface_and_download_progress_are_rendered(
    tmp_path: Path, monkeypatch
) -> None:
    monkeypatch.setattr(MainWindow, "_start_hardware_detection", lambda self: None)
    app = QApplication.instance() or QApplication([])
    settings = AppSettings(interface_language=InterfaceLanguageChoice.RUSSIAN)
    window = MainWindow(
        SettingsStore(tmp_path / "settings.json"),
        settings,
        tmp_path / "application.log",
    )
    window._on_progress(
        ProgressUpdate(
            JobStatus.DOWNLOADING_MODEL,
            0,
            3,
            downloaded_bytes=256 * 1024**2,
            download_total_bytes=512 * 1024**2,
            download_bytes_per_second=8 * 1024**2,
            message_key="detail.model_download",
            message_values=(("model", "medium"), ("files", 5), ("size", "512 MiB")),
        )
    )
    app.processEvents()
    assert window.start_button.text() == "Начать расшифровку"
    assert window.status_label.text() == "Загрузка модели"
    assert window.progress_bar.value() == 500
    assert "50.0%" in window.progress_text.text()
    assert "8.0 MiB/\u0441" in window.metrics_label.text()
    assert not window.pause_button.isEnabled()
    window.close()
