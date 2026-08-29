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
    InterfaceLanguageChoice,
    LanguageChoice,
    ModelChoice,
    ThemeChoice,
)
from telegram_media_transcriber.i18n import Translator


class SettingsDialog(QDialog):
    def __init__(
        self,
        settings: AppSettings,
        cuda_available: bool,
        parent=None,
        translator: Translator | None = None,
    ) -> None:
        super().__init__(parent)
        self.translator = translator or Translator.from_choice(settings.interface_language)
        self.tr = self.translator.text
        self.setWindowTitle(self.tr("action.settings"))
        self.setMinimumWidth(560)
        self._cuda_available = cuda_available
        layout = QVBoxLayout(self)
        intro = QLabel(self.tr("settings.intro"))
        intro.setWordWrap(True)
        intro.setProperty("muted", True)
        layout.addWidget(intro)
        self._initialize_fields(settings, cuda_available)
        layout.addLayout(self._build_form())
        note = QLabel(self.tr("settings.note"))
        note.setWordWrap(True)
        note.setProperty("muted", True)
        layout.addWidget(note)
        layout.addLayout(self._build_dialog_controls())

    def _initialize_fields(self, settings: AppSettings, cuda_available: bool) -> None:
        self.device = _enum_combo(DeviceChoice, settings.device, self.translator)
        cuda_index = self.device.findData(DeviceChoice.CUDA)
        if cuda_index >= 0:
            model = self.device.model()
            item = model.item(cuda_index)
            if item is not None:
                item.setEnabled(cuda_available)
        self.model = _enum_combo(ModelChoice, settings.model, self.translator)
        self.language = _enum_combo(LanguageChoice, settings.language, self.translator)
        self.interface_language = _enum_combo(
            InterfaceLanguageChoice,
            settings.interface_language,
            self.translator,
        )
        self.compute = QComboBox()
        self.compute.addItems(["auto", "float16", "int8_float16", "int8", "float32"])
        self.compute.setCurrentText(settings.compute_type)
        self.theme = _enum_combo(ThemeChoice, settings.theme, self.translator)
        self.log_level = QComboBox()
        self.log_level.addItems(["DEBUG", "INFO", "WARNING", "ERROR"])
        self.log_level.setCurrentText(settings.log_level)
        self.threads = QSpinBox()
        self.threads.setRange(0, 256)
        self.threads.setValue(settings.cpu_threads)
        self.threads.setSpecialValueText(self.tr("choice.automatic"))
        self.output = QLineEdit(settings.output_directory)
        self.cache = QLineEdit(settings.cache_directory or str(AppPaths.discover().model_cache_dir))
        self.open_result = QCheckBox(self.tr("settings.open_result"))
        self.open_result.setChecked(settings.open_result_when_done)
        self.include_context = QCheckBox(self.tr("settings.include_context"))
        self.include_context.setChecked(settings.include_context)
        self.before = QSpinBox()
        self.before.setRange(0, 20)
        self.before.setValue(settings.context_before)
        self.after = QSpinBox()
        self.after.setRange(0, 20)
        self.after.setValue(settings.context_after)

    def _build_form(self) -> QFormLayout:
        form = QFormLayout()
        form.setHorizontalSpacing(20)
        form.setVerticalSpacing(12)
        form.addRow(self.tr("field.device"), self.device)
        form.addRow(self.tr("field.model"), self.model)
        form.addRow(self.tr("field.recognition_language"), self.language)
        form.addRow(self.tr("field.interface_language"), self.interface_language)
        form.addRow(self.tr("field.compute"), self.compute)
        form.addRow(self.tr("field.cpu_threads"), self.threads)
        form.addRow(self.tr("field.theme"), self.theme)
        form.addRow(self.tr("field.log_detail"), self.log_level)
        form.addRow(
            self.tr("field.output_folder"),
            _path_row(self.output, self, "output", self.translator),
        )
        form.addRow(
            self.tr("field.cache_folder"),
            _path_row(self.cache, self, "cache", self.translator),
        )
        form.addRow("", self.open_result)
        form.addRow("", self.include_context)
        context_row = QHBoxLayout()
        context_row.addWidget(QLabel(self.tr("field.before")))
        context_row.addWidget(self.before)
        context_row.addSpacing(16)
        context_row.addWidget(QLabel(self.tr("field.after")))
        context_row.addWidget(self.after)
        context_row.addStretch()
        form.addRow(self.tr("field.context_messages"), context_row)
        return form

    def _build_dialog_controls(self) -> QHBoxLayout:
        controls = QHBoxLayout()
        reset = QPushButton(self.tr("action.restore_defaults"))
        reset.clicked.connect(self._restore_defaults)
        controls.addWidget(reset)
        controls.addStretch()
        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Cancel | QDialogButtonBox.StandardButton.Save
        )
        save_button = buttons.button(QDialogButtonBox.StandardButton.Save)
        cancel_button = buttons.button(QDialogButtonBox.StandardButton.Cancel)
        if save_button is not None:
            save_button.setText(self.tr("action.save"))
        if cancel_button is not None:
            cancel_button.setText(self.tr("action.cancel"))
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        controls.addWidget(buttons)
        return controls

    def _choose_path(self, target: QLineEdit) -> None:
        selected = QFileDialog.getExistingDirectory(
            self,
            self.tr("dialog.choose_folder"),
            target.text(),
        )
        if selected:
            target.setText(selected)

    def _restore_defaults(self) -> None:
        defaults = AppSettings(cache_directory=str(AppPaths.discover().model_cache_dir))
        for combo, value in (
            (self.device, defaults.device),
            (self.model, defaults.model),
            (self.language, defaults.language),
            (self.interface_language, defaults.interface_language),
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
            interface_language=InterfaceLanguageChoice(
                str(self.interface_language.currentData())
            ),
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


def _enum_combo(enum_type, value, translator: Translator) -> QComboBox:
    labels = {
        DeviceChoice.AUTO: "choice.automatic",
        DeviceChoice.CUDA: "choice.gpu",
        DeviceChoice.CPU: "choice.cpu",
        ModelChoice.SMALL: "choice.small",
        ModelChoice.MEDIUM: "choice.medium",
        ModelChoice.LARGE_V3: "choice.large_v3",
        LanguageChoice.AUTO: "choice.auto_language",
        LanguageChoice.RUSSIAN: "choice.russian",
        LanguageChoice.ENGLISH: "choice.english",
        InterfaceLanguageChoice.SYSTEM: "choice.system",
        InterfaceLanguageChoice.RUSSIAN: "choice.russian",
        InterfaceLanguageChoice.ENGLISH: "choice.english",
        ThemeChoice.SYSTEM: "choice.system",
        ThemeChoice.LIGHT: "choice.light",
        ThemeChoice.DARK: "choice.dark",
    }
    combo = QComboBox()
    for member in enum_type:
        combo.addItem(translator.text(labels[member]), member)
    combo.setCurrentIndex(combo.findData(value, Qt.ItemDataRole.UserRole))
    return combo


def _path_row(
    line_edit: QLineEdit,
    dialog: SettingsDialog,
    target_name: str,
    translator: Translator,
):
    row = QHBoxLayout()
    row.addWidget(line_edit, 1)
    button = QPushButton(translator.text("action.browse"))
    target = dialog.output if target_name == "output" else dialog.cache
    button.clicked.connect(lambda: dialog._choose_path(target))
    row.addWidget(button)
    return row
