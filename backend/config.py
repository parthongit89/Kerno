from pathlib import Path
from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

BASE_DIR = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=BASE_DIR / ".env", env_file_encoding="utf-8", extra="ignore")

    KERNO_MODELS_DIR: Path = BASE_DIR / "models"
    KERNO_CORS_ORIGINS: str = "https://kerno-nine.vercel.app,http://localhost:8000,http://127.0.0.1:8000"
    KERNO_RATE_LIMIT_PER_MIN: int = 60
    DATABASE_URL: str | None = None
    DEBUG: bool = False

    @field_validator("DATABASE_URL")
    @classmethod
    def require_tls_for_postgres(cls, value: str | None) -> str | None:
        if not value:
            return None
        if value.startswith("postgres") and "sslmode=require" not in value and "sslmode=verify-full" not in value:
            raise ValueError("PostgreSQL DATABASE_URL must enforce TLS (sslmode=require or sslmode=verify-full).")
        return value

    @property
    def cors_origins(self) -> list[str]:
        return [o.strip() for o in self.KERNO_CORS_ORIGINS.split(",") if o.strip()]


settings = Settings()
