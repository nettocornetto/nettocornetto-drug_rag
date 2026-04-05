from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import AliasChoices, Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_prefix="MSD_RAG_",
        extra="ignore",
    )

    app_name: str = "MSD Vietnam Pharma Sales RAG Demo"
    host: str = "0.0.0.0"
    port: int = 8000

    qdrant_url: str = "http://qdrant:6333"
    qdrant_collection: str = "msd_vietnam_sales_rag"
    qdrant_startup_timeout_seconds: int = 90

    data_dir: Path = Path("data/state")
    repository_path: Path = Path("data/state/repository.json")
    seed_dir: Path = Path("data/seed")
    artifacts_dir: Path = Path("artifacts")
    api_base_url: str = "http://localhost:8000"

    embedding_model: str = "BAAI/bge-small-en-v1.5"
    dense_top_k: int = 12
    sparse_top_k: int = 12
    retrieval_top_k: int = 5
    chunk_max_chars: int = 900
    chunk_min_chars: int = 220
    answer_sentence_limit: int = 4
    unsupported_threshold: float = 0.62
    demo_minimum_faithfulness: float = 0.7

    generator_backend: str = "local"
    openai_api_key: str | None = Field(
        default=None,
        validation_alias=AliasChoices("MSD_RAG_OPENAI_API_KEY", "OPENAI_API_KEY"),
    )
    openai_model: str = Field(
        default="gpt-4o-mini",
        validation_alias=AliasChoices("MSD_RAG_OPENAI_MODEL", "OPENAI_MODEL"),
    )

    def ensure_directories(self) -> None:
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.seed_dir.mkdir(parents=True, exist_ok=True)
        self.artifacts_dir.mkdir(parents=True, exist_ok=True)
        self.repository_path.parent.mkdir(parents=True, exist_ok=True)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    settings = Settings()
    settings.ensure_directories()
    return settings
