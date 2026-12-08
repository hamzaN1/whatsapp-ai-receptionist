from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """All runtime configuration, loaded from environment variables / `.env`."""

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # LLM
    openai_api_key: str = ""
    openai_model: str = "gpt-4.1-mini"
    embedding_backend: Literal["openai", "hash"] = "openai"
    embedding_model: str = "text-embedding-3-small"

    # WhatsApp Cloud API
    whatsapp_access_token: str = ""
    whatsapp_phone_number_id: str = ""
    whatsapp_verify_token: str = "change-me"
    whatsapp_app_secret: str = ""
    whatsapp_api_version: str = "v21.0"

    # Storage & data
    database_url: str = "sqlite:///./data/receptionist.db"
    clinic_config_path: Path = Path("data/clinic.json")
    knowledge_dir: Path = Path("data/knowledge")
    index_path: Path | None = Path("data/index.npz")

    # Admin dashboard
    admin_username: str = "admin"
    admin_password: str = "change-me"

    # Google Sheets lead sync (optional)
    google_sheets_id: str = ""
    google_service_account_file: str = ""

    # Agent behaviour
    history_limit: int = 20
    max_agent_steps: int = 6
    rag_top_k: int = 4

    @property
    def whatsapp_enabled(self) -> bool:
        return bool(self.whatsapp_access_token and self.whatsapp_phone_number_id)


@lru_cache
def get_settings() -> Settings:
    return Settings()
