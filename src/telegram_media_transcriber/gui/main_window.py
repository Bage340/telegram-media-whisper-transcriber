from __future__ import annotations

import logging
import time
from pathlib import Path

from PySide6.QtCore import Qt, QThread, QTimer, QUrl, Signal
from PySide6.QtGui import QCloseEvent, QDesktopServices, QDragEnterEvent, QDropEvent
from PySide6.QtWidgets import (
    QApplication,
    QComboBox,
    QFileDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from telegram_media_transcriber.diagnostics import anonymized_diagnostic_report, log_environment
from telegram_media_transcriber.domain import (
    AppSettings,
    DeviceChoice,
    HardwareInfo,
    InputAnalysis,
    JobStatus,
    LanguageChoice,
    ModelChoice,
    ProgressUpdate,
)
from telegram_media_transcriber.errors import BackendUnavailableError
from telegram_media_transcriber.gui.settings_dialog import SettingsDialog
from telegram_media_transcriber.gui.styles import apply_theme
from telegram_media_transcriber.gui.workers import (
    AnalysisWorker,
    HardwareWorker,
    TranscriptionWorker,
)
from telegram_media_transcriber.i18n import Translator
from telegram_media_transcriber.input_package import InputPackage, default_output_directory
from telegram_media_transcriber.pipeline import JobControl, PipelineResult
from telegram_media_transcriber.recommendations import recommend_configuration
from telegram_media_transcriber.settings_store import SettingsStore
from telegram_media_transcriber.system_info import resolve_runtime

LOGGER = logging.getLogger(__name__)
MODEL_JOB_STATUSES = frozenset(
    {
        JobStatus.CHECKING_MODEL,
        JobStatus.DOWNLOADING_MODEL,
        JobStatus.VERIFYING_MODEL,
        JobStatus.LOADING_MODEL,
    }
)

class DropArea(QFrame):
    path_dropped = Signal(Path)

    def __init__(self, translator: Translator) -> None:
        super().__init__()
        tr = translator.text
        self.setObjectName("dropArea")
        self.setProperty("dragActive", False)
        self.setAcceptDrops(True)
        self.setMinimumHeight(170)
        self.setAccessibleName(tr("drop.accessible"))
        layout = QVBoxLayout(self)
        layout.setContentsMargins(28, 28, 28, 28)
        layout.setSpacing(10)
        title = QLabel(tr("drop.title"))
        title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        title.setObjectName("sectionTitle")
        title.setWordWrap(True)
        helper = QLabel(tr("drop.helper"))
        helper.setAlignment(Qt.AlignmentFlag.AlignCenter)
        helper.setWordWrap(True)
        helper.setProperty("muted", True)
        buttons = QHBoxLayout()
        buttons.addStretch()
        self.archive_button = QPushButton(tr("action.choose_archive"))
        self.folder_button = QPushButton(tr("action.choose_folder"))
        buttons.addWidget(self.archive_button)
        buttons.addWidget(self.folder_button)
        buttons.addStretch()
        layout.addStretch()
        layout.addWidget(title)
        layout.addWidget(helper)
        layout.addLayout(buttons)
        layout.addStretch()

    def dragEnterEvent(self, event: QDragEnterEvent) -> None:
        if _single_local_path(event.mimeData()) is not None:
            event.acceptProposedAction()
            self.setProperty("dragActive", True)
            self.style().unpolish(self)
            self.style().polish(self)

    def dragLeaveEvent(self, event) -> None:
        self.setProperty("dragActive", False)
        self.style().unpolish(self)
        self.style().polish(self)
        super().dragLeaveEvent(event)

    def dropEvent(self, event: QDropEvent) -> None:
        self.setProperty("dragActive", False)
        self.style().unpolish(self)
        self.style().polish(self)
        path = _single_local_path(event.mimeData())
        if path is not None:
            event.acceptProposedAction()
            self.path_dropped.emit(path)


class MainWindow(QMainWindow):
    def __init__(
        self,
        settings_store: SettingsStore,
        settings: AppSettings,
        log_file: Path,
    ) -> None:
        super().__init__()
        self.settings_store = settings_store
        self.settings = settings
        self.translator = Translator.from_choice(settings.interface_language)
        self.tr = self.translator.text
        self.log_file = log_file
        self.hardware: HardwareInfo | None = None
        self.package: InputPackage | None = None
        self.analysis: InputAnalysis | None = None
        self.output_directory: Path | None = None
        self.control: JobControl | None = None
        self.analysis_thread: QThread | None = None
        self.hardware_thread: QThread | None = None
        self.job_thread: QThread | None = None
        self.analysis_worker: AnalysisWorker | None = None
        self.hardware_worker: HardwareWorker | None = None
        self.job_worker: TranscriptionWorker | None = None
        self._job_started_at: float | None = None
        self._last_progress_update: ProgressUpdate | None = None
        self._close_requested = False
        self._last_status = JobStatus.IDLE
        self.setWindowTitle(self.tr("app.title"))
        self.resize(1000, 820)
        self.setMinimumSize(760, 640)
        self._build_ui()
        self._sync_selectors()
        self._set_running(False)
        self._start_hardware_detection()
        self._clock = QTimer(self)
        self._clock.setInterval(1000)
        self._clock.timeout.connect(self._update_elapsed_clock)

    def _build_ui(self) -> None:
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        root = QWidget()
        root.setObjectName("root")
        page = QVBoxLayout(root)
        page.setContentsMargins(24, 20, 24, 28)
        page.setSpacing(16)

        self._add_header(page)
        self._add_source_card(page)
        self._add_selection_card(page)
        self._add_hardware_card(page)
        self._add_progress_card(page)
        self._add_action_controls(page)

        scroll.setWidget(root)
        self.setCentralWidget(scroll)

    def _rebuild_ui(self) -> None:
        self.setWindowTitle(self.tr("app.title"))
        self._build_ui()
        self._sync_selectors()
        self._set_running(False)
        if self.hardware is not None:
            self._render_hardware(self.hardware)
        if self.analysis is not None:
            self._render_analysis(self.analysis)
        self.open_result_button.setEnabled(self.output_directory is not None)
        self.copy_path_button.setEnabled(self.output_directory is not None)
        self.errors_button.setEnabled(
            bool(self.output_directory and (self.output_directory / "errors.json").exists())
        )
        self._append_detail(self.tr("detail.language_changed"))

    def _status_text(self, status: JobStatus) -> str:
        return self.tr(f"status.{status.value}")

    def _append_detail(self, message: str) -> None:
        if not message:
            return
        self.details.appendPlainText(f"[{time.strftime('%H:%M:%S')}] {message}")

    def _localized_error(self, error: object) -> str:
        code = str(getattr(error, "code", "")).casefold()
        code_to_key = {
            "network": "error.network",
            "proxy": "error.proxy",
            "timeout": "error.timeout",
            "disk": "error.disk",
            "disk_space": "error.disk",
            "permission": "error.permission",
            "access": "error.access",
            "authentication": "error.access",
            "auth": "error.access",
            "rate_limit": "error.rate_limit",
            "corrupt": "error.corrupt",
            "corruption": "error.corrupt",
            "incomplete": "error.corrupt",
            "invalid_model": "error.generic_download",
            "unknown": "error.generic_download",
        }
        key = code_to_key.get(code)
        if key:
            return self.tr(key)
        return str(error)

    def _localized_cuda_reason(self, reason: str) -> str:
        normalized = reason.casefold()
        if "cuda device detected by ctranslate2" in normalized:
            return self.tr("hardware.cuda_detected")
        if "did not detect a usable cuda device" in normalized:
            return self.tr("hardware.cuda_not_detected")
        if "nvidia hardware was found" in normalized:
            return self.tr("hardware.cuda_unusable")
        return reason

    def _add_header(self, page: QVBoxLayout) -> None:
        header = QHBoxLayout()
        titles = QVBoxLayout()
        title = QLabel(self.tr("app.title"))
        title.setObjectName("title")
        title.setWordWrap(True)
        subtitle = QLabel(self.tr("app.subtitle"))
        subtitle.setProperty("muted", True)
        subtitle.setWordWrap(True)
        titles.addWidget(title)
        titles.addWidget(subtitle)
        header.addLayout(titles)
        header.addStretch()
        self.settings_button = QPushButton(self.tr("action.settings"))
        self.settings_button.clicked.connect(self._open_settings)
        header.addWidget(self.settings_button)
        page.addLayout(header)
        privacy = QLabel(self.tr("app.privacy"))
        privacy.setWordWrap(True)
        privacy.setProperty("success", True)
        page.addWidget(privacy)

    def _add_source_card(self, page: QVBoxLayout) -> None:
        self.drop_area = DropArea(self.translator)
        self.drop_area.archive_button.clicked.connect(self._choose_archive)
        self.drop_area.folder_button.clicked.connect(self._choose_folder)
        self.drop_area.path_dropped.connect(self._select_source)
        page.addWidget(self.drop_area)
        self.source_card, self.source_grid = _card(self.tr("card.export"))
        self.source_values: dict[str, QLabel] = {}
        fields = [
            (self.tr("field.name"), "name"),
            (self.tr("field.path"), "path"),
            (self.tr("field.size"), "size"),
            (self.tr("field.result_json"), "result"),
            (self.tr("field.messages"), "messages"),
            (self.tr("field.voice"), "voice"),
            (self.tr("field.video_messages"), "round_video"),
            (self.tr("field.videos"), "video"),
            (self.tr("field.duration"), "duration"),
            (self.tr("field.skipped"), "skipped"),
        ]
        for row, (label, key) in enumerate(fields):
            value = QLabel("—")
            value.setWordWrap(True)
            value.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
            self.source_grid.addWidget(QLabel(label), row, 0)
            self.source_grid.addWidget(value, row, 1)
            self.source_values[key] = value
        page.addWidget(self.source_card)

    def _add_selection_card(self, page: QVBoxLayout) -> None:
        selection_card, selection_grid = _card(self.tr("card.recognition"))
        self.device_combo = QComboBox()
        self.device_combo.addItem(self.tr("choice.automatic"), DeviceChoice.AUTO)
        self.device_combo.addItem(self.tr("choice.gpu"), DeviceChoice.CUDA)
        self.device_combo.addItem(self.tr("choice.cpu"), DeviceChoice.CPU)
        self.model_combo = QComboBox()
        self.model_combo.addItem(self.tr("choice.small"), ModelChoice.SMALL)
        self.model_combo.addItem(self.tr("choice.medium"), ModelChoice.MEDIUM)
        self.model_combo.addItem(self.tr("choice.large_v3"), ModelChoice.LARGE_V3)
        self.language_combo = QComboBox()
        self.language_combo.addItem(self.tr("choice.auto_language"), LanguageChoice.AUTO)
        self.language_combo.addItem(self.tr("choice.russian"), LanguageChoice.RUSSIAN)
        self.language_combo.addItem(self.tr("choice.english"), LanguageChoice.ENGLISH)
        selection_grid.addWidget(QLabel(self.tr("field.device")), 0, 0)
        selection_grid.addWidget(self.device_combo, 0, 1)
        selection_grid.addWidget(QLabel(self.tr("field.model")), 1, 0)
        selection_grid.addWidget(self.model_combo, 1, 1)
        selection_grid.addWidget(QLabel(self.tr("field.recognition_language")), 2, 0)
        selection_grid.addWidget(self.language_combo, 2, 1)
        self.model_help = QLabel()
        self.model_help.setWordWrap(True)
        self.model_help.setProperty("muted", True)
        selection_grid.addWidget(self.model_help, 3, 0, 1, 2)
        self.warning_label = QLabel()
        self.warning_label.setWordWrap(True)
        self.warning_label.setProperty("warning", True)
        selection_grid.addWidget(self.warning_label, 4, 0, 1, 2)
        for combo in (self.device_combo, self.model_combo, self.language_combo):
            combo.currentIndexChanged.connect(self._selection_changed)
        page.addWidget(selection_card)

    def _add_hardware_card(self, page: QVBoxLayout) -> None:
        hardware_card, hardware_grid = _card(self.tr("card.system"))
        self.hardware_label = QLabel(self.tr("hardware.detecting"))
        self.hardware_label.setWordWrap(True)
        self.recommendation_label = QLabel(self.tr("hardware.recommendation_pending"))
        self.recommendation_label.setWordWrap(True)
        self.recommendation_label.setProperty("success", True)
        hardware_grid.addWidget(self.hardware_label, 0, 0)
        hardware_grid.addWidget(self.recommendation_label, 1, 0)
        page.addWidget(hardware_card)

    def _add_progress_card(self, page: QVBoxLayout) -> None:
        progress_card, progress_grid = _card(self.tr("card.transcription"))
        self.status_label = QLabel(self._status_text(JobStatus.IDLE))
        self.status_label.setObjectName("sectionTitle")
        self.active_device_label = QLabel(self.tr("progress.active_device", device="—"))
        self.active_device_label.setProperty("muted", True)
        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 1000)
        self.progress_bar.setValue(0)
        self.progress_text = QLabel(self.tr("progress.waiting"))
        self.current_label = QLabel(self.tr("progress.current_none"))
        self.current_label.setWordWrap(True)
        self.metrics_label = QLabel(self.tr("progress.metrics_waiting"))
        self.metrics_label.setProperty("muted", True)
        progress_grid.addWidget(self.status_label, 0, 0)
        progress_grid.addWidget(self.active_device_label, 0, 1)
        progress_grid.addWidget(self.progress_bar, 1, 0, 1, 2)
        progress_grid.addWidget(self.progress_text, 2, 0, 1, 2)
        progress_grid.addWidget(self.current_label, 3, 0, 1, 2)
        progress_grid.addWidget(self.metrics_label, 4, 0, 1, 2)
        self.details = QPlainTextEdit()
        self.details.setReadOnly(True)
        self.details.setMaximumBlockCount(500)
        self.details.setMinimumHeight(110)
        self.details.setVisible(False)
        progress_grid.addWidget(self.details, 5, 0, 1, 2)
        self.details_button = QPushButton(self.tr("action.show_details"))
        self.details_button.clicked.connect(self._toggle_details)
        progress_grid.addWidget(self.details_button, 6, 0, 1, 2, Qt.AlignmentFlag.AlignLeft)
        page.addWidget(progress_card)

    def _add_action_controls(self, page: QVBoxLayout) -> None:
        self.start_button = QPushButton(self.tr("action.start"))
        self.start_button.setProperty("primary", True)
        self.start_button.clicked.connect(self._start_job)
        page.addWidget(self.start_button)
        controls = QGridLayout()
        controls.setHorizontalSpacing(8)
        controls.setVerticalSpacing(8)
        self.pause_button = QPushButton(self.tr("action.pause"))
        self.pause_button.clicked.connect(self._toggle_pause)
        self.stop_button = QPushButton(self.tr("action.stop"))
        self.stop_button.clicked.connect(self._stop_job)
        self.open_result_button = QPushButton(self.tr("action.open_result"))
        self.open_result_button.clicked.connect(self._open_result)
        self.copy_path_button = QPushButton(self.tr("action.copy_result"))
        self.copy_path_button.clicked.connect(self._copy_result_path)
        self.errors_button = QPushButton(self.tr("action.view_errors"))
        self.errors_button.clicked.connect(self._view_errors)
        self.log_button = QPushButton(self.tr("action.open_log"))
        self.log_button.clicked.connect(lambda: _open_local_path(self.log_file))
        self.logs_folder_button = QPushButton(self.tr("action.open_logs"))
        self.logs_folder_button.clicked.connect(lambda: _open_local_path(self.log_file.parent))
        self.diagnostics_button = QPushButton(self.tr("action.copy_diagnostics"))
        self.diagnostics_button.clicked.connect(self._copy_diagnostics)
        secondary_buttons = (
            self.pause_button,
            self.stop_button,
            self.open_result_button,
            self.copy_path_button,
            self.errors_button,
            self.log_button,
            self.logs_folder_button,
            self.diagnostics_button,
        )
        for index, button in enumerate(secondary_buttons):
            controls.addWidget(button, index // 2, index % 2)
            controls.setColumnStretch(index % 2, 1)
        page.addLayout(controls)

    def _start_hardware_detection(self) -> None:
        thread = QThread(self)
        worker = HardwareWorker()
        worker.moveToThread(thread)
        thread.started.connect(worker.run)
        worker.finished.connect(self._hardware_ready)
        worker.failed.connect(self._hardware_failed)
        worker.finished.connect(thread.quit)
        worker.failed.connect(thread.quit)
        worker.finished.connect(worker.deleteLater)
        worker.failed.connect(worker.deleteLater)
        thread.finished.connect(thread.deleteLater)
        thread.finished.connect(self._hardware_thread_closed)
        self.hardware_worker = worker
        self.hardware_thread = thread
        thread.start()

    def _hardware_thread_closed(self) -> None:
        self.hardware_worker = None
        self.hardware_thread = None
        self._close_after_background_work()

    def _hardware_ready(self, hardware: HardwareInfo) -> None:
        self.hardware = hardware
        log_environment(LOGGER, hardware)
        self._render_hardware(hardware)
        self._update_start_enabled()

    def _hardware_failed(self, error: object, trace: str) -> None:
        LOGGER.error("Hardware detection failed\n%s", trace)
        message = self.tr("detail.hardware_failed", message=str(error))
        self._last_status = JobStatus.ERROR
        self.status_label.setText(self._status_text(JobStatus.ERROR))
        self.hardware_label.setText(message)
        self._append_detail(message)
        QMessageBox.critical(self, self.tr("dialog.hardware_failed"), message)
        self._update_start_enabled()

    def _render_hardware(self, hardware: HardwareInfo) -> None:
        gpu = hardware.gpu_name or self.tr("hardware.none")
        unknown = self.tr("common.unknown")
        not_installed = self.tr("common.not_installed")
        vram = f"{hardware.vram_gb:.1f} GiB" if hardware.vram_gb is not None else unknown
        ram = f"{hardware.ram_gb:.1f} GiB" if hardware.ram_gb is not None else unknown
        cuda = self.tr("common.available") if hardware.cuda_available else self.tr(
            "common.unavailable"
        )
        self.hardware_label.setText(
            f"CPU: {hardware.cpu_name}\nRAM: {ram}\nGPU: {gpu}\nVRAM: {vram}\n"
            f"{self.tr('hardware.driver')}: {hardware.nvidia_driver or unknown}\n"
            f"CUDA: {cuda} — {self._localized_cuda_reason(hardware.cuda_reason)}\n"
            f"CTranslate2: {hardware.ctranslate2_version or not_installed} · "
            f"faster-whisper: {hardware.faster_whisper_version or not_installed}\n"
            f"PyAV: {hardware.pyav_version or not_installed} · "
            f"cuBLAS: {hardware.cublas_version or not_installed} · "
            f"cuDNN: {hardware.cudnn_version or not_installed}"
        )
        cuda_index = self.device_combo.findData(DeviceChoice.CUDA)
        item = self.device_combo.model().item(cuda_index)
        if item is not None:
            item.setEnabled(hardware.cuda_available)
            item.setToolTip("" if hardware.cuda_available else hardware.cuda_reason)
        recommendation = recommend_configuration(hardware)
        if recommendation.device == DeviceChoice.CUDA:
            self.recommendation_label.setText(
                self.tr(
                    "recommend.gpu",
                    model=recommendation.model.value,
                    gpu=hardware.gpu_name or self.tr("hardware.cuda_gpu"),
                )
            )
        else:
            self.recommendation_label.setText(
                self.tr("recommend.cpu", model=recommendation.model.value)
            )
        self._update_model_guidance()

    def _choose_archive(self) -> None:
        selected, _ = QFileDialog.getOpenFileName(
            self,
            self.tr("dialog.choose_export"),
            "",
            self.tr("dialog.zip_filter"),
        )
        if selected:
            self._select_source(Path(selected))

    def _choose_folder(self) -> None:
        selected = QFileDialog.getExistingDirectory(
            self,
            self.tr("dialog.choose_extracted"),
        )
        if selected:
            self._select_source(Path(selected))

    def _select_source(self, source: Path) -> None:
        if self.analysis_thread is not None or self.job_thread is not None:
            return
        self.package = None
        self.analysis = None
        self._last_status = JobStatus.PREPARING
        self.status_label.setText(self._status_text(JobStatus.PREPARING))
        self._append_detail(self.tr("detail.validating", name=source.name))
        self.start_button.setEnabled(False)
        thread = QThread(self)
        worker = AnalysisWorker(source, self.settings)
        worker.moveToThread(thread)
        thread.started.connect(worker.run)
        worker.finished.connect(self._analysis_ready)
        worker.failed.connect(self._analysis_failed)
        worker.finished.connect(thread.quit)
        worker.failed.connect(thread.quit)
        worker.finished.connect(worker.deleteLater)
        worker.failed.connect(worker.deleteLater)
        thread.finished.connect(thread.deleteLater)
        thread.finished.connect(self._analysis_thread_closed)
        self.analysis_worker = worker
        self.analysis_thread = thread
        thread.start()

    def _analysis_thread_closed(self) -> None:
        self.analysis_worker = None
        self.analysis_thread = None
        self._close_after_background_work()

    def _analysis_ready(self, package: InputPackage, analysis: InputAnalysis) -> None:
        self.package = package
        self.analysis = analysis
        self._last_status = JobStatus.IDLE
        self.status_label.setText(self._status_text(JobStatus.IDLE))
        self._render_analysis(analysis)
        self._append_detail(
            self.tr(
                "detail.validated",
                candidates=analysis.candidate_count,
                skipped=analysis.skipped_count,
            )
        )
        if analysis.candidate_count == 0:
            QMessageBox.information(
                self,
                self.tr("dialog.no_media_title"),
                self.tr("dialog.no_media_body"),
            )
        self._update_start_enabled()

    def _render_analysis(self, analysis: InputAnalysis) -> None:
        values = {
            "name": analysis.source_name,
            "path": str(analysis.source_path),
            "size": _format_size(analysis.source_size_bytes),
            "result": self.tr("source.found"),
            "messages": f"{analysis.message_count:,}",
            "voice": f"{analysis.voice_count:,}",
            "round_video": f"{analysis.video_message_count:,}",
            "video": f"{analysis.video_count:,}",
            "duration": _format_time(analysis.approximate_duration_seconds),
            "skipped": f"{analysis.skipped_count:,}",
        }
        for key, value in values.items():
            self.source_values[key].setText(value)

    def _analysis_failed(self, error: object, trace: str) -> None:
        LOGGER.error("Input analysis failed\n%s", trace)
        message = str(error)
        self._last_status = JobStatus.ERROR
        self.status_label.setText(self._status_text(JobStatus.ERROR))
        self._append_detail(self.tr("detail.input_failed", message=message))
        QMessageBox.critical(self, self.tr("dialog.invalid_export"), message)
        self._update_start_enabled()

    def _selection_changed(self) -> None:
        self.settings.device = DeviceChoice(str(self.device_combo.currentData()))
        self.settings.model = ModelChoice(str(self.model_combo.currentData()))
        self.settings.language = LanguageChoice(str(self.language_combo.currentData()))
        self.settings_store.save(self.settings)
        self._update_model_guidance()

    def _sync_selectors(self) -> None:
        for combo, value in (
            (self.device_combo, self.settings.device),
            (self.model_combo, self.settings.model),
            (self.language_combo, self.settings.language),
        ):
            index = combo.findData(value)
            if index >= 0:
                combo.setCurrentIndex(index)
        self._update_model_guidance()

    def _update_model_guidance(self) -> None:
        model = ModelChoice(str(self.model_combo.currentData() or self.settings.model))
        self.model_help.setText(
            self.tr(
                "model.guidance",
                model=model.value,
                description=self.tr(f"model.{model.value}.description"),
                speed=self.tr(f"model.{model.value}.speed"),
                accuracy=self.tr(f"model.{model.value}.accuracy"),
                memory=self.tr(f"model.{model.value}.memory"),
            )
        )
        if self.hardware is None:
            self.warning_label.clear()
        else:
            device = DeviceChoice(str(self.device_combo.currentData()))
            effective_cpu = device == DeviceChoice.CPU or (
                device == DeviceChoice.AUTO and not self.hardware.cuda_available
            )
            if model == ModelChoice.LARGE_V3 and effective_cpu:
                warning = self.tr("warning.large_cpu")
            elif (
                model == ModelChoice.LARGE_V3
                and self.hardware.vram_gb is not None
                and self.hardware.vram_gb < 8
            ):
                warning = self.tr("warning.large_vram")
            else:
                warning = ""
            self.warning_label.setText(warning)

    def _open_settings(self) -> None:
        dialog = SettingsDialog(
            self.settings,
            bool(self.hardware and self.hardware.cuda_available),
            self,
            translator=self.translator,
        )
        if dialog.exec() != SettingsDialog.DialogCode.Accepted:
            return
        old_context = (
            self.settings.context_before,
            self.settings.context_after,
            self.settings.include_context,
        )
        old_interface_language = self.settings.interface_language
        self.settings = dialog.value()
        self.settings_store.save(self.settings)
        apply_theme(QApplication.instance(), self.settings.theme)
        if self.settings.interface_language != old_interface_language:
            self.translator = Translator.from_choice(self.settings.interface_language)
            self.tr = self.translator.text
            self._rebuild_ui()
        else:
            self._sync_selectors()
        new_context = (
            self.settings.context_before,
            self.settings.context_after,
            self.settings.include_context,
        )
        if self.analysis is not None and old_context != new_context:
            self._select_source(self.analysis.source_path)

    def _start_job(self) -> None:
        if self.package is None or self.analysis is None or self.hardware is None:
            return
        try:
            runtime = resolve_runtime(self.settings, self.hardware)
        except BackendUnavailableError as exc:
            QMessageBox.critical(self, self.tr("dialog.device_unavailable"), str(exc))
            return
        output = (
            Path(self.settings.output_directory).expanduser()
            if self.settings.output_directory
            else default_output_directory(self.analysis.source_path)
        )
        output = output.resolve(strict=False)
        resume = False
        checkpoint_path = output / "checkpoint.json"
        if checkpoint_path.exists():
            choice = _resume_choice(self, self.translator)
            if choice == "cancel":
                return
            resume = choice == "resume"
            if not resume:
                _reset_known_outputs(output)
        self.output_directory = output
        self.control = JobControl()
        self._set_running(True)
        self._job_started_at = time.monotonic()
        self._clock.start()
        self.active_device_label.setText(
            self.tr(
                "progress.active_device",
                device=(
                    f"{runtime.display_name} · {runtime.device.upper()} · "
                    f"{runtime.compute_type.upper()}"
                ),
            )
        )
        LOGGER.info(
            "Starting source=%s output=%s model=%s device=%s compute_type=%s",
            self.analysis.source_path,
            output,
            self.settings.model.value,
            runtime.device,
            runtime.compute_type,
        )
        thread = QThread(self)
        worker = TranscriptionWorker(
            self.package,
            self.settings,
            runtime,
            output,
            self.control,
            resume=resume,
        )
        worker.moveToThread(thread)
        thread.started.connect(worker.run)
        worker.progress.connect(self._on_progress)
        worker.finished.connect(self._job_finished)
        worker.failed.connect(self._job_failed)
        worker.finished.connect(thread.quit)
        worker.failed.connect(thread.quit)
        worker.finished.connect(worker.deleteLater)
        worker.failed.connect(worker.deleteLater)
        thread.finished.connect(thread.deleteLater)
        thread.finished.connect(self._job_thread_closed)
        self.job_worker = worker
        self.job_thread = thread
        thread.start()

    def _on_progress(self, update: ProgressUpdate) -> None:
        self._last_progress_update = update
        self._last_status = update.status
        self.status_label.setText(self._status_text(update.status))
        self._render_progress_bar(update)
        self._render_progress_context(update)
        self._render_progress_metrics(update)
        self._render_progress_detail(update)
        self.pause_button.setEnabled(
            update.status in {JobStatus.TRANSCRIBING, JobStatus.PAUSED}
        )

    def _render_progress_bar(self, update: ProgressUpdate) -> None:
        if update.status == JobStatus.DOWNLOADING_MODEL and update.download_total_bytes:
            download_percent = min(
                1.0,
                update.downloaded_bytes / update.download_total_bytes,
            )
            self.progress_bar.setRange(0, 1000)
            self.progress_bar.setValue(round(download_percent * 1000))
            self.progress_text.setText(
                self.tr(
                    "progress.download",
                    downloaded=_format_size(update.downloaded_bytes),
                    total=_format_size(update.download_total_bytes),
                    percent=download_percent * 100,
                )
            )
            return
        if update.status in MODEL_JOB_STATUSES:
            self.progress_bar.setRange(0, 0)
            self.progress_text.setText(
                self.tr(
                    "progress.download_unknown",
                    downloaded=_format_size(update.downloaded_bytes),
                )
                if update.downloaded_bytes
                else self.tr("progress.model", model=self.settings.model.value)
            )
            return
        percent = update.completed / update.total if update.total else 0
        self.progress_bar.setRange(0, 1000)
        self.progress_bar.setValue(round(percent * 1000))
        self.progress_text.setText(
            self.tr(
                "progress.files",
                completed=update.completed,
                total=update.total,
                percent=percent * 100,
            )
        )

    def _render_progress_context(self, update: ProgressUpdate) -> None:
        if update.current_file:
            self.current_label.setText(
                self.tr("progress.current_file", file=update.current_file)
                + "\n"
                + (
                    f"{update.current_sender} · {update.current_date} · "
                    f"{self.tr(f'media.{update.current_type}')}"
                )
            )
        elif update.status in MODEL_JOB_STATUSES:
            self.current_label.setText(
                self.tr("progress.model", model=self.settings.model.value)
            )

    def _render_progress_metrics(self, update: ProgressUpdate) -> None:
        remaining = (
            _format_time(update.estimated_remaining_seconds)
            if update.estimated_remaining_seconds
            else "—"
        )
        if update.status == JobStatus.DOWNLOADING_MODEL and update.download_bytes_per_second:
            speed = self.tr(
                "progress.download_speed",
                speed=_format_size(round(update.download_bytes_per_second)),
            )
        else:
            speed = (
                self.tr("progress.realtime_speed", speed=update.realtime_factor)
                if update.realtime_factor
                else "—"
            )
        self.metrics_label.setText(
            self.tr(
                "progress.metrics",
                elapsed=_format_time(update.elapsed_seconds),
                remaining=remaining,
                speed=speed,
            )
        )

    def _render_progress_detail(self, update: ProgressUpdate) -> None:
        if update.message_key:
            self._append_detail(
                self.tr(update.message_key, **dict(update.message_values))
            )
        elif update.detail:
            self._append_detail(update.detail)

    def _toggle_pause(self) -> None:
        if self.control is None:
            return
        if self.control.paused:
            self.control.resume()
            self.pause_button.setText(self.tr("action.pause"))
            self.status_label.setText(self._status_text(JobStatus.TRANSCRIBING))
            self._append_detail(self.tr("detail.resumed"))
        else:
            self.control.pause()
            self.pause_button.setText(self.tr("action.resume"))
            self.status_label.setText(self._status_text(JobStatus.PAUSED))
            self._append_detail(self.tr("detail.pause_requested"))

    def _stop_job(self) -> None:
        if self.control is not None:
            self.control.request_stop()
            self.stop_button.setEnabled(False)
            self._append_detail(self.tr("detail.stop_requested"))

    def _job_finished(self, result: PipelineResult) -> None:
        self._clock.stop()
        self._set_running(False)
        self.control = None
        self._last_status = result.status
        self.status_label.setText(self._status_text(result.status))
        self._append_detail(
            self.tr(
                "detail.finished",
                succeeded=result.succeeded,
                failed=result.failed,
                skipped=result.skipped_from_checkpoint,
            )
        )
        self.errors_button.setEnabled(result.failed > 0)
        if result.status in {JobStatus.COMPLETE, JobStatus.COMPLETE_WITH_ERRORS}:
            QMessageBox.information(
                self,
                self.tr("dialog.complete_title"),
                self.tr(
                    "dialog.complete_body",
                    succeeded=result.succeeded,
                    failed=result.failed,
                    path=result.output_directory,
                ),
            )
            if self.settings.open_result_when_done:
                _open_local_path(result.output_directory)

    def _job_failed(self, error: object, trace: str) -> None:
        LOGGER.error("Transcription job failed\n%s", trace)
        self._clock.stop()
        self._set_running(False)
        self.control = None
        self._last_status = JobStatus.ERROR
        self.status_label.setText(self._status_text(JobStatus.ERROR))
        localized_message = self._localized_error(error)
        self._append_detail(self.tr("detail.critical", message=localized_message))
        QMessageBox.critical(
            self,
            self.tr("dialog.failed_title"),
            self.tr(
                "dialog.failed_body",
                message=localized_message,
                log=self.log_file,
            ),
        )

    def _job_thread_closed(self) -> None:
        self.job_worker = None
        self.job_thread = None
        self._update_start_enabled()
        self._close_after_background_work()

    def _close_after_background_work(self) -> None:
        if (
            self._close_requested
            and self.hardware_thread is None
            and self.analysis_thread is None
            and self.job_thread is None
        ):
            QTimer.singleShot(0, self.close)

    def _set_running(self, running: bool) -> None:
        self.start_button.setEnabled(not running)
        self.pause_button.setEnabled(
            running and self._last_status in {JobStatus.TRANSCRIBING, JobStatus.PAUSED}
        )
        self.stop_button.setEnabled(running)
        self.settings_button.setEnabled(not running)
        self.drop_area.setEnabled(not running)
        self.device_combo.setEnabled(not running)
        self.model_combo.setEnabled(not running)
        self.language_combo.setEnabled(not running)
        self.open_result_button.setEnabled(not running and self.output_directory is not None)
        self.copy_path_button.setEnabled(not running and self.output_directory is not None)
        self.errors_button.setEnabled(not running and self.output_directory is not None)
        if not running:
            self.pause_button.setText(self.tr("action.pause"))
            self.stop_button.setEnabled(False)
            self._update_start_enabled()

    def _update_start_enabled(self) -> None:
        can_start = (
            self.job_thread is None
            and self.package is not None
            and self.analysis is not None
            and self.analysis.candidate_count > 0
            and self.hardware is not None
        )
        self.start_button.setEnabled(can_start)

    def _update_elapsed_clock(self) -> None:
        if self._job_started_at is None:
            return
        elapsed = time.monotonic() - self._job_started_at
        update = self._last_progress_update
        remaining = (
            _format_time(update.estimated_remaining_seconds)
            if update and update.estimated_remaining_seconds
            else "—"
        )
        if update and update.status == JobStatus.DOWNLOADING_MODEL and update.download_bytes_per_second:
            speed = self.tr(
                "progress.download_speed",
                speed=_format_size(round(update.download_bytes_per_second)),
            )
        elif update and update.realtime_factor:
            speed = self.tr("progress.realtime_speed", speed=update.realtime_factor)
        else:
            speed = "—"
        self.metrics_label.setText(
            self.tr(
                "progress.metrics",
                elapsed=_format_time(elapsed),
                remaining=remaining,
                speed=speed,
            )
        )

    def _toggle_details(self) -> None:
        visible = not self.details.isVisible()
        self.details.setVisible(visible)
        self.details_button.setText(
            self.tr("action.hide_details" if visible else "action.show_details")
        )

    def _open_result(self) -> None:
        if self.output_directory is not None:
            _open_local_path(self.output_directory)

    def _copy_result_path(self) -> None:
        if self.output_directory is not None:
            QApplication.clipboard().setText(str(self.output_directory))

    def _view_errors(self) -> None:
        if self.output_directory is None:
            return
        errors_path = self.output_directory / "errors.json"
        if not errors_path.exists():
            QMessageBox.information(
                self,
                self.tr("dialog.errors"),
                self.tr("dialog.no_error_report"),
            )
            return
        _open_local_path(errors_path)

    def _copy_diagnostics(self) -> None:
        if self.hardware is None:
            QMessageBox.information(
                self,
                self.tr("dialog.diagnostics"),
                self.tr("dialog.hardware_running"),
            )
            return
        report = anonymized_diagnostic_report(
            self.hardware,
            self.settings,
            last_status=self._last_status.value,
        )
        QApplication.clipboard().setText(report)
        QMessageBox.information(
            self,
            self.tr("dialog.diagnostics_copied"),
            self.tr("dialog.diagnostics_body"),
        )

    def closeEvent(self, event: QCloseEvent) -> None:
        if self.job_thread is not None:
            if _confirm_stop(self, self.translator):
                self._close_requested = True
                self._stop_job()
            event.ignore()
            return
        if self.hardware_thread is not None or self.analysis_thread is not None:
            self._close_requested = True
            event.ignore()
            return
        event.accept()


def _card(title: str) -> tuple[QFrame, QGridLayout]:
    frame = QFrame()
    frame.setProperty("card", True)
    outer = QVBoxLayout(frame)
    outer.setContentsMargins(18, 16, 18, 16)
    outer.setSpacing(12)
    label = QLabel(title)
    label.setObjectName("sectionTitle")
    outer.addWidget(label)
    grid = QGridLayout()
    grid.setHorizontalSpacing(18)
    grid.setVerticalSpacing(8)
    grid.setColumnStretch(1, 1)
    outer.addLayout(grid)
    return frame, grid


def _single_local_path(mime_data) -> Path | None:
    if not mime_data.hasUrls():
        return None
    urls = [url for url in mime_data.urls() if url.isLocalFile()]
    if len(urls) != 1:
        return None
    path = Path(urls[0].toLocalFile())
    if path.is_dir() or (path.is_file() and path.suffix.casefold() == ".zip"):
        return path
    return None


def _format_size(byte_count: int) -> str:
    value = float(byte_count)
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if value < 1024 or unit == "TiB":
            return f"{value:.1f} {unit}"
        value /= 1024
    return f"{value:.1f} TiB"


def _format_time(seconds: float | None) -> str:
    if seconds is None:
        return "—"
    total = max(0, round(seconds))
    hours, remainder = divmod(total, 3600)
    minutes, seconds = divmod(remainder, 60)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}" if hours else f"{minutes:02d}:{seconds:02d}"


def _open_local_path(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True) if path.suffix else path.mkdir(
        parents=True, exist_ok=True
    )
    QDesktopServices.openUrl(QUrl.fromLocalFile(str(path)))


def _resume_choice(parent: QWidget, translator: Translator) -> str:
    tr = translator.text
    box = QMessageBox(parent)
    box.setWindowTitle(tr("dialog.resume_title"))
    box.setText(tr("dialog.resume_body"))
    resume_button = box.addButton(tr("action.continue"), QMessageBox.ButtonRole.AcceptRole)
    restart_button = box.addButton(tr("action.restart"), QMessageBox.ButtonRole.DestructiveRole)
    cancel_button = box.addButton(QMessageBox.StandardButton.Cancel)
    cancel_button.setText(tr("action.cancel"))
    box.exec()
    clicked = box.clickedButton()
    if clicked == resume_button:
        return "resume"
    if clicked == restart_button:
        return "restart"
    if clicked == cancel_button:
        return "cancel"
    return "cancel"


def _confirm_stop(parent: QWidget, translator: Translator) -> bool:
    tr = translator.text
    box = QMessageBox(parent)
    box.setWindowTitle(tr("dialog.stop_title"))
    box.setText(tr("dialog.stop_body"))
    yes_button = box.addButton(tr("action.yes"), QMessageBox.ButtonRole.AcceptRole)
    cancel_button = box.addButton(tr("action.cancel"), QMessageBox.ButtonRole.RejectRole)
    box.exec()
    return box.clickedButton() == yes_button and box.clickedButton() != cancel_button


def _reset_known_outputs(output: Path) -> None:
    for name in (
        "checkpoint.json",
        "transcripts.json",
        "transcripts.md",
        "errors.json",
        "session.json",
    ):
        (output / name).unlink(missing_ok=True)
