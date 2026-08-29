from pathlib import Path
from types import SimpleNamespace

from telegram_media_transcriber.backend import BackendConfiguration, FasterWhisperBackend
from telegram_media_transcriber.domain import RuntimeSelection


def test_backend_uses_verified_local_model_without_hidden_download(
    tmp_path: Path, monkeypatch
) -> None:
    calls: list[tuple[str, dict[str, object]]] = []

    class FakeWhisperModel:
        def __init__(self, source: str, **kwargs: object) -> None:
            calls.append((source, kwargs))
            self.model = SimpleNamespace(device="cpu")

    monkeypatch.setitem(
        __import__("sys").modules,
        "faster_whisper",
        SimpleNamespace(WhisperModel=FakeWhisperModel),
    )
    model_path = tmp_path / "snapshot"
    model_path.mkdir()
    FasterWhisperBackend(
        BackendConfiguration(
            "small",
            RuntimeSelection("cpu", "int8", "Synthetic CPU"),
            tmp_path / "cache",
            model_path=model_path,
        )
    )
    source, kwargs = calls[0]
    assert source == str(model_path)
    assert kwargs["local_files_only"] is True
    assert "download_root" not in kwargs
