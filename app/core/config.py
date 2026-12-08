from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings loaded from environment variables or .env file."""

    app_name: str = "MLGuard"
    app_env: str = "development"
    secret_key: str = "mlguard-local-dev-secret-key-change-in-production-9f8a7b6c5d4e"
    algorithm: str = "HS256"
    access_token_expire_minutes: int = 60
    database_url: str = "sqlite:///./data/mlguard.db"
    data_dir: str = "./data"
    max_upload_bytes: int = 50 * 1024 * 1024  # 50 MB default limit
    log_level: str = "INFO"

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )


@lru_cache
def get_settings() -> Settings:
    """Return a cached Settings instance."""
    return Settings()
