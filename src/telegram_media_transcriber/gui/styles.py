from __future__ import annotations

from PySide6.QtGui import QPalette
from PySide6.QtWidgets import QApplication

from telegram_media_transcriber.domain import ThemeChoice

LIGHT = {
    "background": "#F5F7FA",
    "surface": "#FFFFFF",
    "surface_alt": "#E8EEF3",
    "text": "#17202A",
    "muted": "#52606D",
    "border": "#B8C4CE",
    "primary": "#0F766E",
    "primary_hover": "#115E59",
    "on_primary": "#FFFFFF",
    "focus": "#0D9488",
    "danger": "#B42318",
    "warning": "#8A4B08",
    "success": "#146C43",
}

DARK = {
    "background": "#111827",
    "surface": "#1F2937",
    "surface_alt": "#273548",
    "text": "#F3F4F6",
    "muted": "#C5CED8",
    "border": "#566274",
    "primary": "#2DD4BF",
    "primary_hover": "#5EEAD4",
    "on_primary": "#0F172A",
    "focus": "#5EEAD4",
    "danger": "#FCA5A5",
    "warning": "#FCD34D",
    "success": "#6EE7B7",
}


def apply_theme(app: QApplication, theme: ThemeChoice) -> None:
    if theme == ThemeChoice.SYSTEM:
        is_dark = app.palette().color(QPalette.ColorRole.Window).lightness() < 128
    else:
        is_dark = theme == ThemeChoice.DARK
    colors = DARK if is_dark else LIGHT
    app.setStyleSheet(
        f"""
        * {{
            font-family: "Segoe UI";
            font-size: 10pt;
            color: {colors["text"]};
        }}
        QMainWindow, QDialog, QWidget#root {{ background: {colors["background"]}; }}
        QFrame[card="true"] {{
            background: {colors["surface"]};
            border: 1px solid {colors["border"]};
            border-radius: 10px;
        }}
        QFrame#dropArea {{
            background: {colors["surface"]};
            border: 2px dashed {colors["border"]};
            border-radius: 12px;
        }}
        QFrame#dropArea[dragActive="true"] {{
            border-color: {colors["primary"]};
            background: {colors["surface_alt"]};
        }}
        QLabel#title {{ font-size: 19pt; font-weight: 650; }}
        QLabel#sectionTitle {{ font-size: 12pt; font-weight: 650; }}
        QLabel[muted="true"] {{ color: {colors["muted"]}; }}
        QLabel[warning="true"] {{ color: {colors["warning"]}; font-weight: 600; }}
        QLabel[success="true"] {{ color: {colors["success"]}; font-weight: 600; }}
        QPushButton {{
            background: {colors["surface_alt"]};
            border: 1px solid {colors["border"]};
            border-radius: 7px;
            padding: 8px 14px;
            min-height: 22px;
        }}
        QPushButton:hover {{ border-color: {colors["primary"]}; }}
        QPushButton:focus, QComboBox:focus, QLineEdit:focus, QSpinBox:focus {{
            border: 2px solid {colors["focus"]};
        }}
        QPushButton:disabled, QComboBox:disabled {{ color: {colors["muted"]}; background: {colors["surface_alt"]}; }}
        QPushButton[primary="true"] {{
            background: {colors["primary"]};
            color: {colors["on_primary"]};
            border-color: {colors["primary"]};
            font-size: 11pt;
            font-weight: 650;
            min-height: 32px;
        }}
        QPushButton[primary="true"]:hover {{ background: {colors["primary_hover"]}; }}
        QComboBox, QLineEdit, QSpinBox, QPlainTextEdit {{
            background: {colors["surface"]};
            border: 1px solid {colors["border"]};
            border-radius: 6px;
            padding: 6px;
            selection-background-color: {colors["primary"]};
        }}
        QProgressBar {{
            background: {colors["surface_alt"]};
            border: 1px solid {colors["border"]};
            border-radius: 6px;
            text-align: center;
            min-height: 18px;
        }}
        QProgressBar::chunk {{ background: {colors["primary"]}; border-radius: 5px; }}
        QScrollArea {{ border: none; background: transparent; }}
        QToolTip {{ background: {colors["surface"]}; color: {colors["text"]}; border: 1px solid {colors["border"]}; }}
        """
    )
