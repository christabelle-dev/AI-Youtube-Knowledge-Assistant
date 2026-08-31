from __future__ import annotations

from functools import lru_cache

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = "AI YouTube Knowledge Assistant"
    environment: str = "development"
    api_prefix: str = "/api/v1"

    database_url: str = (
        "postgresql+psycopg://app:app@postgres:5432/youtube_assistant"
    )

    redis_url: str = "redis://redis:6379/0"

    jwt_secret: str = Field(min_length=32)
    jwt_algorithm: str = "HS256"
    access_token_minutes: int = Field(default=15, ge=1, le=120)
    refresh_token_days: int = Field(default=14, ge=1, le=90)

    cors_origins: str = "http://localhost:8501"

    request_max_bytes: int = Field(default=32_768, ge=1024)

    rate_limit_enabled: bool = True
    auth_rate_limit: int = Field(default=10, ge=1)
    video_rate_limit: int = Field(default=10, ge=1)
    question_rate_limit: int = Field(default=30, ge=1)

    youtube_api_key: str | None = None
    supadata_api_key: str | None = None
    groq_api_key: str | None = None

    # AI generation
    ai_provider: str = "groq"
    groq_model: str = "openai/gpt-oss-120b"

    # Embeddings
    embedding_provider: str = "sentence_transformers"
    embedding_model: str = "BAAI/bge-base-en-v1.5"

    # Retrieval
    retrieval_min_score: float = Field(default=0.32, ge=0, le=1)

    # Transcript chunking
    chunk_target_chars: int = Field(default=2_400, ge=500, le=10_000)
    chunk_overlap_segments: int = Field(default=1, ge=0, le=10)

    @property
    def cors_origin_list(self) -> list[str]:
        return [
            origin.strip()
            for origin in self.cors_origins.split(",")
            if origin.strip()
        ]


@lru_cache
def get_settings() -> Settings:
    return Settings()