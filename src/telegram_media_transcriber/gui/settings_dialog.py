from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
)

from telegram_media_transcriber.app_paths import AppPaths
from telegram_media_transcriber.domain import (
    AppSettings,
    DeviceChoice,
    LanguageChoice,
    ModelChoice,
    ThemeChoice,
)


class SettingsDialog(QDialog):
    def __init__(self, settings: AppSettings, cuda_available: bool, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Settings")
        self.setMinimumWidth(560)
        self._cuda_available = cuda_available
        layout = QVBoxLayout(self)
        intro = QLabel(
            "Recognition, storage, and appearance settings are stored only on this computer."
        )
        intro.setWordWrap(True)
        intro.setProperty("muted", True)
        layout.addWidget(intro)
        form = QFormLayout()
        form.setHorizontalSpacing(20)
        form.setVerticalSpacing(12)
        self.device = _enum_combo(DeviceChoice, settings.device)
        cuda_index = self.device.findData(DeviceChoice.CUDA)
        if cuda_index >= 0:
            model = self.device.model()
            item = model.item(cuda_index)
            if item is not None:
                item.setEnabled(cuda_available)
        self.model = _enum_combo(ModelChoice, settings.model)
        self.language = _enum_combo(LanguageChoice, settings.language)
        self.compute = QComboBox()
        self.compute.addItems(["auto", "float16", "int8_float16", "int8", "float32"])
        self.compute.setCurrentText(settings.compute_type)
        self.theme = _enum_combo(ThemeChoice, settings.theme)
        self.log_level = QComboBox()
        self.log_level.addItems(["DEBUG", "INFO", "WARNING", "ERROR"])
        self.log_level.setCurrentText(settings.log_level)
        self.threads = QSpinBox()
        self.threads.setRange(0, 256)
        self.threads.setValue(settings.cpu_threads)
        self.threads.setSpecialValueText("Automatic")
        self.output = QLineEdit(settings.output_directory)
        self.cache = QLineEdit(settings.cache_directory or str(AppPaths.discover().model_cache_dir))
        self.open_result = QCheckBox("Open the result folder when processing finishes")
        self.open_result.setChecked(settings.open_result_when_done)
        self.include_context = QCheckBox("Include nearby text-message context")
        self.include_context.setChecked(settings.include_context)
        self.before = QSpinBox()
        self.before.setRange(0, 20)
        self.before.setValue(settings.context_before)
        self.after = QSpinBox()
        self.after.setRange(0, 20)
        self.after.setValue(settings.context_after)
        form.addRow("Device", self.device)
        form.addRow("Model", self.model)
        form.addRow("Language", self.language)
        form.addRow("Compute type", self.compute)
        form.addRow("CPU threads", self.threads)
        form.addRow("Theme", self.theme)
        form.addRow("Log detail", self.log_level)
        form.addRow("Default output folder", _path_row(self.output, self, "output"))
        form.addRow("Model cache folder", _path_row(self.cache, self, "cache"))
        form.addRow("", self.open_result)
        form.addRow("", self.include_context)
        context_row = QHBoxLayout()
        context_row.addWidget(QLabel("Before"))
        context_row.addWidget(self.before)
        context_row.addSpacing(16)
        context_row.addWidget(QLabel("After"))
        context_row.addWidget(self.after)
        context_row.addStretch()
        form.addRow("Context messages", context_row)
        layout.addLayout(form)
        note = QLabel(
            "Model requirements vary with backend versions, compute type, and input. "
            "Manual GPU mode never falls back to CPU."
        )
        note.setWordWrap(True)
        note.setProperty("muted", True)
        layout.addWidget(note)
        controls = QHBoxLayout()
        reset = QPushButton("Restore defaults")
        reset.clicked.connect(self._restore_defaults)
        controls.addWidget(reset)
        controls.addStretch()
        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Cancel | QDialogButtonBox.StandardButton.Save
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        controls.addWidget(buttons)
        layout.addLayout(controls)

    def _choose_path(self, target: QLineEdit) -> None:
        selected = QFileDialog.getExistingDirectory(self, "Choose folder", target.text())
        if selected:
            target.setText(selected)

    def _restore_defaults(self) -> None:
        defaults = AppSettings(cache_directory=str(AppPaths.discover().model_cache_dir))
        for combo, value in (
            (self.device, defaults.device),
            (self.model, defaults.model),
            (self.language, defaults.language),
            (self.theme, defaults.theme),
        ):
            combo.setCurrentIndex(combo.findData(value))
        self.compute.setCurrentText(defaults.compute_type)
        self.threads.setValue(defaults.cpu_threads)
        self.log_level.setCurrentText(defaults.log_level)
        self.output.clear()
        self.cache.setText(defaults.cache_directory)
        self.open_result.setChecked(defaults.open_result_when_done)
        self.include_context.setChecked(defaults.include_context)
        self.before.setValue(defaults.context_before)
        self.after.setValue(defaults.context_after)

    def value(self) -> AppSettings:
        return AppSettings(
            device=DeviceChoice(str(self.device.currentData())),
            model=ModelChoice(str(self.model.currentData())),
            language=LanguageChoice(str(self.language.currentData())),
            theme=ThemeChoice(str(self.theme.currentData())),
            output_directory=self.output.text().strip(),
            cache_directory=self.cache.text().strip() or str(AppPaths.discover().model_cache_dir),
            log_level=self.log_level.currentText(),
            cpu_threads=self.threads.value(),
            compute_type=self.compute.currentText(),
            open_result_when_done=self.open_result.isChecked(),
            include_context=self.include_context.isChecked(),
            context_before=self.before.value(),
            context_after=self.after.value(),
        )


def _enum_combo(enum_type, value) -> QComboBox:
    labels = {
        DeviceChoice.AUTO: "Automatic",
        DeviceChoice.CUDA: "GPU (CUDA)",
        DeviceChoice.CPU: "CPU",
        ModelChoice.SMALL: "Small",
        ModelChoice.MEDIUM: "Medium",
        ModelChoice.LARGE_V3: "Large-v3",
        LanguageChoice.AUTO: "Auto",
        LanguageChoice.RUSSIAN: "Russian",
        LanguageChoice.ENGLISH: "English",
        ThemeChoice.SYSTEM: "System",
        ThemeChoice.LIGHT: "Light",
        ThemeChoice.DARK: "Dark",
    }
    combo = QComboBox()
    for member in enum_type:
        combo.addItem(labels[member], member)
    combo.setCurrentIndex(combo.findData(value, Qt.ItemDataRole.UserRole))
    return combo


def _path_row(line_edit: QLineEdit, dialog: SettingsDialog, target_name: str):
    row = QHBoxLayout()
    row.addWidget(line_edit, 1)
    button = QPushButton("Browse")
    target = dialog.output if target_name == "output" else dialog.cache
    button.clicked.connect(lambda: dialog._choose_path(target))
    row.addWidget(button)
    return row
