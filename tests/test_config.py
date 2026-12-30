from pathlib import Path

import pytest
from dotenv import dotenv_values
from pydantic import ValidationError

from helpers.config import Settings

ENV_EXAMPLE = Path(__file__).resolve().parents[1] / ".env.example"


@pytest.fixture(autouse=True)
def clean_environment(monkeypatch):
    """Keep keys set on this machine out of the tests."""
    for name in Settings.model_fields:
        monkeypatch.delenv(name, raising=False)


@pytest.fixture
def env_file(tmp_path):
    return tmp_path / ".env"


def test_loads_settings_from_env_file(env_file):
    env_file.write_text("LLM_API_KEY=fake-key\nLLM_MODEL=fake-model\n")

    settings = Settings(_env_file=env_file)

    assert settings.LLM_API_KEY.get_secret_value() == "fake-key"
    assert settings.LLM_MODEL == "fake-model"
    assert "fake-key" not in repr(settings)


def test_blank_setting_fails_without_showing_the_key(env_file):
    env_file.write_text("LLM_API_KEY=fake-key\nLLM_MODEL=\n")

    with pytest.raises(ValidationError, match="LLM_MODEL") as error:
        Settings(_env_file=env_file)

    assert "fake-key" not in str(error.value)


def test_env_example_lists_every_setting():
    assert set(dotenv_values(ENV_EXAMPLE)) == set(Settings.model_fields)
