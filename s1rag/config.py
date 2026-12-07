"""Load config.yaml and environment secrets into one settings object."""

from __future__ import annotations

from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, SecretStr, field_validator
from pydantic_settings import (
    BaseSettings,
    PydanticBaseSettingsSource,
    SettingsConfigDict,
    YamlConfigSettingsSource,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = REPO_ROOT / "config.yaml"
ENV_PATH = REPO_ROOT / ".env"


def _resolve_repo_path(path: Path) -> Path:
    if path.is_absolute():
        return path
    return REPO_ROOT / path


class ModelSpec(BaseModel):
    provider: str
    model: str


class ModelDefaults(BaseModel):
    temperature: float
    timeout_s: float
    max_retries: int


class ModelsSettings(BaseModel):
    s1: ModelSpec
    gen_small: ModelSpec
    gen_large: ModelSpec
    judge: ModelSpec
    defaults: ModelDefaults


class EmbedderSettings(BaseModel):
    provider: str
    model: str
    batch_size: int


class RerankerSettings(BaseModel):
    provider: str
    model: str
    keep: int


class RetrievalSettings(BaseModel):
    dense_k: int
    sparse_k: int


class CrawlSourceSettings(BaseModel):
    name: str
    seeds: list[str]
    role: str
    include: list[str] = Field(default_factory=list)
    max_pages: int | None = None
    url_contains: list[str] = Field(default_factory=list)


class CrawlSettings(BaseModel):
    """Crawl policy from config.yaml. The snapshot crawler reads these fields."""

    snapshot_date: str
    sources: list[CrawlSourceSettings]
    exclude_patterns: list[str]
    rate_per_host_rps: float


class IngestSettings(BaseModel):
    s1: bool


class StoreSettings(BaseModel):
    qdrant_path: Path = Field(
        default=Path("s1rag/store/qdrant"),
        validate_default=True,
    )
    # Embedded sqlite lives at qdrant_path. Ingest talks to the server so vectors stay on disk.
    qdrant_url: str | None = None

    @field_validator("qdrant_path", mode="after")
    @classmethod
    def resolve_qdrant_path(cls, path: Path) -> Path:
        return _resolve_repo_path(path)


class RunsSettings(BaseModel):
    repeats: int
    questions: str


class ArmSettings(BaseModel):
    """One experiment arm. Fields match the design; unused switches stay unset."""

    model_config = ConfigDict(extra="forbid")

    rag: bool | None = None
    routing: str | None = None
    filter: bool | None = None
    ingest_s1: bool | None = None


class Settings(BaseSettings):
    models: ModelsSettings
    embedder: EmbedderSettings
    reranker: RerankerSettings
    retrieval: RetrievalSettings
    crawl: CrawlSettings
    ingest: IngestSettings
    arms: dict[str, ArmSettings]
    runs: RunsSettings
    store: StoreSettings = Field(default_factory=StoreSettings)
    openai_api_key: SecretStr | None = None

    model_config = SettingsConfigDict(
        yaml_file=CONFIG_PATH,
        env_file=ENV_PATH,
        env_file_encoding="utf-8",
        env_nested_delimiter="__",
        extra="ignore",
    )

    @classmethod
    def settings_customise_sources(
            cls,
            settings_cls: type[BaseSettings],
            init_settings: PydanticBaseSettingsSource,
            env_settings: PydanticBaseSettingsSource,
            dotenv_settings: PydanticBaseSettingsSource,
            file_secret_settings: PydanticBaseSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        # Earlier sources win. Env and .env override config.yaml.
        return (
            init_settings,
            env_settings,
            dotenv_settings,
            YamlConfigSettingsSource(settings_cls),
            file_secret_settings,
        )


def load_settings() -> Settings:
    return Settings()
