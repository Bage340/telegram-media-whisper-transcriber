from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import StrEnum
from pathlib import Path
from typing import Any


class DeviceChoice(StrEnum):
    AUTO = "auto"
    CUDA = "cuda"
    CPU = "cpu"


class ModelChoice(StrEnum):
    SMALL = "small"
    MEDIUM = "medium"
    LARGE_V3 = "large-v3"


class LanguageChoice(StrEnum):
    AUTO = "auto"
    RUSSIAN = "ru"
    ENGLISH = "en"


class ThemeChoice(StrEnum):
    SYSTEM = "system"
    LIGHT = "light"
    DARK = "dark"


class InterfaceLanguageChoice(StrEnum):
    SYSTEM = "system"
    RUSSIAN = "ru"
    ENGLISH = "en"


class MediaKind(StrEnum):
    VOICE = "voice_message"
    VIDEO_MESSAGE = "video_message"
    VIDEO = "video_file"


class JobStatus(StrEnum):
    IDLE = "idle"
    PREPARING = "preparing"
    CHECKING_MODEL = "checking_model"
    DOWNLOADING_MODEL = "downloading_model"
    VERIFYING_MODEL = "verifying_model"
    LOADING_MODEL = "loading_model"
    TRANSCRIBING = "transcribing"
    SAVING = "saving"
    PAUSED = "paused"
    COMPLETE = "complete"
    COMPLETE_WITH_ERRORS = "complete_with_errors"
    ERROR = "error"
    STOPPED = "stopped"


@dataclass(frozen=True, slots=True)
class MessageContext:
    before: tuple[str, ...] = ()
    after: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class MediaMessage:
    message_id: int | str
    date: str
    sender: str
    sender_id: str
    media_kind: MediaKind
    relative_path: str
    duration_seconds: float | None
    context: MessageContext = MessageContext()
    chat_name: str = ""
    chat_id: str = ""


@dataclass(frozen=True, slots=True)
class InputAnalysis:
    source_name: str
    source_path: Path
    source_size_bytes: int
    result_json_found: bool
    message_count: int
    voice_count: int
    video_message_count: int
    video_count: int
    approximate_duration_seconds: float
    skipped_count: int
    candidate_count: int
    fingerprint: str


@dataclass(frozen=True, slots=True)
class HardwareInfo:
    os_name: str
    python_version: str
    cpu_name: str
    ram_gb: float | None
    gpu_name: str | None
    vram_gb: float | None
    cuda_available: bool
    cuda_reason: str
    nvidia_driver: str | None = None
    ctranslate2_version: str | None = None
    faster_whisper_version: str | None = None
    pyav_version: str | None = None
    cublas_version: str | None = None
    cudnn_version: str | None = None


@dataclass(frozen=True, slots=True)
class RuntimeSelection:
    device: str
    compute_type: str
    display_name: str


@dataclass(slots=True)
class AppSettings:
    device: DeviceChoice = DeviceChoice.AUTO
    model: ModelChoice = ModelChoice.MEDIUM
    language: LanguageChoice = LanguageChoice.AUTO
    interface_language: InterfaceLanguageChoice = InterfaceLanguageChoice.SYSTEM
    theme: ThemeChoice = ThemeChoice.SYSTEM
    output_directory: str = ""
    cache_directory: str = ""
    log_level: str = "INFO"
    cpu_threads: int = 0
    compute_type: str = "auto"
    open_result_when_done: bool = True
    include_context: bool = True
    context_before: int = 2
    context_after: int = 2

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class SegmentData:
    start: float
    end: float
    text: str
    avg_log_probability: float | None = None
    no_speech_probability: float | None = None
    compression_ratio: float | None = None


@dataclass(frozen=True, slots=True)
class TranscriptionData:
    text: str
    language: str | None
    language_probability: float | None
    duration_seconds: float | None
    segments: tuple[SegmentData, ...] = ()


@dataclass(frozen=True, slots=True)
class TranscriptRecord:
    message_id: int | str
    date: str
    sender: str
    sender_id: str
    media_type: str
    relative_path: str
    duration_seconds: float | None
    text: str
    detected_language: str | None
    language_probability: float | None
    context_before: tuple[str, ...]
    context_after: tuple[str, ...]
    processing_seconds: float
    segments: tuple[SegmentData, ...] = ()
    chat_name: str = ""
    chat_id: str = ""
    status: str = "succeeded"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class FailureRecord:
    message_id: int | str
    relative_path: str
    category: str
    message: str
    chat_name: str = ""
    chat_id: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class SessionState:
    status: JobStatus
    source_fingerprint: str
    model: str
    device: str
    compute_type: str
    language: str
    started_at: str
    finished_at: str | None = None
    completed_count: int = 0
    failed_count: int = 0
    skipped_count: int = 0
    stopped_by_user: bool = False
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["status"] = self.status.value
        return data


@dataclass(frozen=True, slots=True)
class ProgressUpdate:
    status: JobStatus
    completed: int
    total: int
    current_file: str = ""
    current_sender: str = ""
    current_date: str = ""
    current_type: str = ""
    detail: str = ""
    elapsed_seconds: float = 0.0
    estimated_remaining_seconds: float | None = None
    realtime_factor: float | None = None
    downloaded_bytes: int = 0
    download_total_bytes: int | None = None
    download_bytes_per_second: float | None = None
    download_files_completed: int = 0
    download_files_total: int = 0
    message_key: str = ""
    message_values: tuple[tuple[str, str | int | float], ...] = ()
