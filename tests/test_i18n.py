from pathlib import Path

from telegram_media_transcriber.domain import AppSettings, InterfaceLanguageChoice
from telegram_media_transcriber.i18n import (
    Translator,
    missing_russian_keys,
    resolve_interface_language,
)
from telegram_media_transcriber.settings_store import SettingsStore, settings_from_dict


def test_system_interface_language_uses_russian_only_for_primary_ru_locale() -> None:
    assert resolve_interface_language(InterfaceLanguageChoice.SYSTEM, ["ru-RU", "en-US"]) == "ru"
    assert resolve_interface_language(InterfaceLanguageChoice.SYSTEM, ["ru_RU"]) == "ru"
    assert resolve_interface_language(InterfaceLanguageChoice.SYSTEM, ["de-DE", "ru-RU"]) == "en"
    assert resolve_interface_language(InterfaceLanguageChoice.SYSTEM, []) == "en"


def test_explicit_interface_language_overrides_system_locale() -> None:
    assert resolve_interface_language(InterfaceLanguageChoice.RUSSIAN, ["en-US"]) == "ru"
    assert resolve_interface_language(InterfaceLanguageChoice.ENGLISH, ["ru-RU"]) == "en"


def test_russian_catalog_covers_all_declared_messages() -> None:
    assert missing_russian_keys() == frozenset()
    translator = Translator("ru")
    assert translator.text("action.start") == "Начать расшифровку"
    assert "Large-v3" in translator.text(
        "detail.model_download", model="Large-v3", files=5, size="2.9 GiB"
    )


def test_interface_language_setting_is_tolerant_and_independent() -> None:
    assert settings_from_dict({}).interface_language == InterfaceLanguageChoice.SYSTEM
    assert settings_from_dict({"interface_language": "ru"}).interface_language == (
        InterfaceLanguageChoice.RUSSIAN
    )
    assert settings_from_dict({"interface_language": "invalid"}).interface_language == (
        InterfaceLanguageChoice.SYSTEM
    )


def test_interface_language_round_trips_through_settings_file(tmp_path: Path) -> None:
    store = SettingsStore(tmp_path / "settings.json")
    store.save(AppSettings(interface_language=InterfaceLanguageChoice.RUSSIAN))
    assert store.load().interface_language == InterfaceLanguageChoice.RUSSIAN
