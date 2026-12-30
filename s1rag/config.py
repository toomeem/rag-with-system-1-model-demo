"""Load config.yaml and environment secrets into one settings object."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated, Literal

from pydantic import AfterValidator, BaseModel, ConfigDict, Field, SecretStr, field_validator, model_validator
from pydantic_settings import (
    BaseSettings,
    PydanticBaseSettingsSource,
    SettingsConfigDict,
    YamlConfigSettingsSource,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = REPO_ROOT / "config.yaml"
# The experiment arms and the studies that compare them.
ARMS_PATH = REPO_ROOT / "s1rag" / "experiments" / "arms.yaml"
ENV_PATH = REPO_ROOT / ".env"


def _resolve_repo_path(path: Path) -> Path:
    if path.is_absolute():
        return path
    return REPO_ROOT / path


RepoPath = Annotated[Path, AfterValidator(_resolve_repo_path)]


class ModelSpec(BaseModel):
    provider: str
    model: str
    # Set only for a model that rejects models.defaults.temperature.
    temperature: float | None = None
    # "none" turns reasoning off, which OpenAI requires before it accepts temperature 0.
    reasoning_effort: str | None = None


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
    # Batches an index build has in flight at once; the token-rate limit decides how many are worth sending.
    in_flight: int = Field(ge=1)


class RerankerSettings(BaseModel):
    # pipeline/rerank.py speaks OpenRouter's rerank API and no other.
    provider: Literal["openrouter"]
    model: str
    keep: int


class RetrievalSettings(BaseModel):
    dense_k: int
    sparse_k: int


class CrawlSourceSettings(BaseModel):
    name: str
    seeds: list[str]
    role: str
    max_pages: int | None = None
    url_contains: list[str] = Field(default_factory=list)


class CrawlSettings(BaseModel):
    """Crawl policy from config.yaml, read by `s1rag snapshot`."""

    snapshot_date: str
    sources: list[CrawlSourceSettings]
    exclude_patterns: list[str]
    rate_per_host_rps: float


class IngestSettings(BaseModel):
    s1: bool
    # Pages whose S1 calls a build has in flight at once. A page's calls go out one after another.
    s1_in_flight: int = Field(ge=1)
    # Pages a build reads ahead of the oldest page still with S1. Pages leave S1 in order, so a page with many calls
    # stalls the workers once they run out of pages behind it; at 2 x s1_in_flight a build reached about 15 calls
    # a second against OpenRouter's limit of about 22.
    s1_read_ahead: int = Field(ge=1)


class StoreSettings(BaseModel):
    # On-disk storage for the local Qdrant server. This is the index.
    qdrant_path: RepoPath = Field(
        default=Path("s1rag/store/qdrant-server/storage"),
        validate_default=True,
    )
    qdrant_url: str | None = None
    llm_cache_path: RepoPath = Field(default=Path("s1rag/data/llm_cache.sqlite"), validate_default=True)
    # What S1 repair did to each flagged chunk, written by a build with ingest.s1 on.
    lineage_path: RepoPath = Field(default=Path("s1rag/data/chunk_lineage.sqlite"), validate_default=True)


class RunsSettings(BaseModel):
    repeats: int
    questions: RepoPath


class ArmSettings(BaseModel):
    """One experiment arm. Fields match the design; unused switches stay unset."""

    model_config = ConfigDict(extra="forbid")

    # The arm's key under arms. Settings fills it in, so an arm's name and settings cannot come apart.
    name: str
    rag: bool | None = None
    # The caller decides random and oracle routes and hands each one to the pipeline.
    routing: Literal["small", "large", "s1", "random", "oracle"]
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
    # The arms each study compares, by name.
    studies: dict[str, list[str]]
    runs: RunsSettings
    store: StoreSettings = Field(default_factory=StoreSettings)
    openai_api_key: SecretStr | None = None
    openrouter_api_key: SecretStr | None = None

    model_config = SettingsConfigDict(
        yaml_file=(CONFIG_PATH, ARMS_PATH),
        env_file=ENV_PATH,
        env_file_encoding="utf-8",
        env_nested_delimiter="__",
        extra="ignore",
    )

    @field_validator("arms", mode="before")
    @classmethod
    def name_each_arm(cls, arms: object) -> object:
        if not isinstance(arms, dict):
            return arms
        return {key: {"name": key, **arm} if isinstance(arm, dict) else arm for key, arm in arms.items()}

    @field_validator("arms", mode="after")
    @classmethod
    def reject_misnamed_arms(cls, arms: dict[str, ArmSettings]) -> dict[str, ArmSettings]:
        for key, arm in arms.items():
            if arm.name != key:
                raise ValueError(f"arm {key} is named {arm.name}")
        return arms

    @model_validator(mode="after")
    def reject_unknown_study_arms(self) -> Settings:
        unknown = sorted({name for names in self.studies.values() for name in names} - self.arms.keys())
        if unknown:
            raise ValueError(f"studies name arms that are not defined: {', '.join(unknown)}")
        return self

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

    def api_key(self, provider: str) -> str:
        """The secret for a provider named in config.yaml."""
        keys = {"openai": self.openai_api_key, "openrouter": self.openrouter_api_key}
        if provider not in keys:
            raise RuntimeError(f"no API key setting for provider {provider}")
        key = keys[provider]
        if key is None:
            raise RuntimeError(f"{provider.upper()}_API_KEY is not set")
        return key.get_secret_value()


def load_settings() -> Settings:
    return Settings()
