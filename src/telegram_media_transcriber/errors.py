class TranscriberError(Exception):
    """Base exception for user-actionable application failures."""


class InputValidationError(TranscriberError):
    """The selected input is not a safe, supported Telegram export."""


class MediaResolutionError(TranscriberError):
    """A media reference cannot be resolved deterministically."""


class BackendUnavailableError(TranscriberError):
    """The requested transcription backend or device is unavailable."""


class CheckpointMismatchError(TranscriberError):
    """A checkpoint does not match the selected source or parameters."""
