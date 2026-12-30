from pathlib import Path

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

ENV_FILE = Path(__file__).resolve().parents[2] / ".env"


class Settings(BaseSettings):
    """Each field is filled from the upper-case name in .env, or from the environment if set there.

    Every field here needs a line in .env.example.
    """

    model_config = SettingsConfigDict(
        env_file=ENV_FILE,
        env_file_encoding="utf-8",
        env_ignore_empty=True,  # `LLM_API_KEY=` counts as missing, not as an empty key
        extra="ignore",
        hide_input_in_errors=True,  # otherwise a missing LLM_MODEL error prints the API key
    )

    # SecretStr prints as ***. Call .get_secret_value() where the key is sent.
    LLM_API_KEY: SecretStr
    LLM_MODEL: str


def get_settings() -> Settings:
    return Settings()
