from __future__ import annotations

import traceback
from pathlib import Path

from PySide6.QtCore import QObject, Signal, Slot

from telegram_media_transcriber.domain import AppSettings, RuntimeSelection
from telegram_media_transcriber.input_package import InputPackage, analyze_input
from telegram_media_transcriber.pipeline import (
    JobControl,
    PipelineRequest,
    PipelineResult,
    run_pipeline,
)
from telegram_media_transcriber.system_info import detect_hardware


class AnalysisWorker(QObject):
    finished = Signal(object, object)
    failed = Signal(object, str)

    def __init__(self, source: Path, settings: AppSettings) -> None:
        super().__init__()
        self.source = source
        self.settings = settings

    @Slot()
    def run(self) -> None:
        try:
            package, analysis = analyze_input(
                self.source,
                context_before=self.settings.context_before,
                context_after=self.settings.context_after,
            )
            self.finished.emit(package, analysis)
        except Exception as exc:
            self.failed.emit(exc, traceback.format_exc())


class HardwareWorker(QObject):
    finished = Signal(object)
    failed = Signal(object, str)

    @Slot()
    def run(self) -> None:
        try:
            self.finished.emit(detect_hardware())
        except Exception as exc:
            self.failed.emit(exc, traceback.format_exc())


class TranscriptionWorker(QObject):
    progress = Signal(object)
    finished = Signal(object)
    failed = Signal(object, str)

    def __init__(
        self,
        package: InputPackage,
        settings: AppSettings,
        runtime: RuntimeSelection,
        output_directory: Path,
        control: JobControl,
        *,
        resume: bool,
    ) -> None:
        super().__init__()
        self.package = package
        self.settings = settings
        self.runtime = runtime
        self.output_directory = output_directory
        self.control = control
        self.resume = resume

    @Slot()
    def run(self) -> None:
        try:
            result: PipelineResult = run_pipeline(
                PipelineRequest(
                    self.package,
                    self.settings,
                    self.runtime,
                    self.output_directory,
                    self.control,
                    self.resume,
                ),
                self.progress.emit,
            )
            self.finished.emit(result)
        except Exception as exc:
            self.failed.emit(exc, traceback.format_exc())
