from __future__ import annotations

import errno
from collections.abc import Sequence
from enum import StrEnum

import httpx
from huggingface_hub.errors import (
    GatedRepoError,
    HfHubHTTPError,
    LocalEntryNotFoundError,
    RepositoryNotFoundError,
)


class ModelDownloadCode(StrEnum):
    INVALID_MODEL = "invalid_model"
    PROXY = "proxy"
    NETWORK = "network"
    TIMEOUT = "timeout"
    RATE_LIMIT = "rate_limit"
    AUTH = "auth"
    DISK = "disk"
    CORRUPTION = "corruption"
    UNKNOWN = "unknown"


class ModelDownloadError(Exception):
    def __init__(
        self,
        code: ModelDownloadCode,
        message: str,
        technical_detail: str,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.technical_detail = technical_detail


def _classify_error(exc: Exception) -> ModelDownloadError:
    technical_detail = f"{type(exc).__name__}: {exc}"
    status_code = _http_status(exc)
    if isinstance(exc, httpx.ProxyError) or status_code == 407:
        return ModelDownloadError(
            ModelDownloadCode.PROXY,
            "The configured proxy could not reach Hugging Face. Check the proxy settings and retry.",
            technical_detail,
        )
    if isinstance(exc, (httpx.TimeoutException, TimeoutError)) or status_code in {408, 504}:
        return ModelDownloadError(
            ModelDownloadCode.TIMEOUT,
            "The model download timed out. Check the connection and retry.",
            technical_detail,
        )
    if status_code == 429:
        return ModelDownloadError(
            ModelDownloadCode.RATE_LIMIT,
            "Hugging Face is limiting downloads temporarily. Wait a few minutes and retry.",
            technical_detail,
        )
    if isinstance(exc, (GatedRepoError, RepositoryNotFoundError)) or status_code in {401, 403}:
        return ModelDownloadError(
            ModelDownloadCode.AUTH,
            "Hugging Face refused access to the model. Check access credentials and retry.",
            technical_detail,
        )
    if _is_disk_error(exc):
        return ModelDownloadError(
            ModelDownloadCode.DISK,
            "The model could not be written to disk. Check free space and cache-folder permissions.",
            technical_detail,
        )
    if isinstance(exc, (httpx.NetworkError, ConnectionError, LocalEntryNotFoundError)) or (
        status_code is not None and status_code >= 500
    ):
        return ModelDownloadError(
            ModelDownloadCode.NETWORK,
            "The model could not be downloaded. Check the internet connection and retry.",
            technical_detail,
        )
    if _looks_corrupt(exc):
        return ModelDownloadError(
            ModelDownloadCode.CORRUPTION,
            "The downloaded model is incomplete or damaged. Clear this model from the cache and retry.",
            technical_detail,
        )
    return ModelDownloadError(
        ModelDownloadCode.UNKNOWN,
        "The model could not be prepared. Retry, or choose another cache folder if the problem continues.",
        technical_detail,
    )


def _http_status(exc: Exception) -> int | None:
    if not isinstance(exc, HfHubHTTPError):
        return None
    return exc.response.status_code


def _is_disk_error(exc: Exception) -> bool:
    return isinstance(exc, OSError) and exc.errno in {
        errno.EACCES,
        errno.EDQUOT,
        errno.ENOSPC,
        errno.EROFS,
    }


def _looks_corrupt(exc: Exception) -> bool:
    detail = str(exc).casefold()
    markers: Sequence[str] = ("corrupt", "checksum", "hash mismatch", "consistency check")
    return any(marker in detail for marker in markers)
