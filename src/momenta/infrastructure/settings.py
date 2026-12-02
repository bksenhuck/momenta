"""Two-layer configuration.

1. ``Settings`` (pydantic-settings): secrets, paths and environment, read from
   ``MOMENTA_*`` variables / ``.env``. Never committed.
2. ``AppConfig``: algorithm parameters (weights, windows, models), read from a
   committed YAML (``configs/default.yaml``). Each module defines its own
   configuration model; here they are only composed.

Environments (dev/test/prod) are separated by ``MOMENTA_ENV`` + ``MOMENTA_CONFIG``.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from momenta.aggregation.config import AggregationConfig
from momenta.analysis.engagement.config import EngagementConfig
from momenta.analysis.replay.config import ReplayConfig
from momenta.analysis.semantic.config import SemanticConfig
from momenta.analysis.timestamps.config import TimestampConfig
from momenta.compilation.config import CompilationConfig
from momenta.core.exceptions import ConfigurationError
from momenta.ingestion.youtube.config import CollectionConfig
from momenta.reporting.config import ReportingConfig
from momenta.transcription.config import TranscriptionConfig


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="MOMENTA_", env_file=".env", env_file_encoding="utf-8", extra="ignore"
    )

    env: Literal["dev", "test", "prod"] = "dev"
    youtube_api_key: SecretStr | None = None
    config: Path = Path("configs/default.yaml")
    data_dir: Path = Path("data")
    reports_dir: Path = Path("reports")
    database_url: str | None = None
    log_level: str = "INFO"
    log_format: Literal["console", "json"] = "console"

    @field_validator("log_level")
    @classmethod
    def _level(cls, v: str) -> str:
        v = v.upper()
        if v not in {"DEBUG", "INFO", "WARNING", "ERROR"}:
            raise ValueError(f"invalid log_level: {v}")
        return v

    @property
    def resolved_database_url(self) -> str:
        return self.database_url or f"sqlite:///{self.data_dir / 'momenta.sqlite'}"

    def require_api_key(self) -> str:
        if self.youtube_api_key is None or not self.youtube_api_key.get_secret_value():
            raise ConfigurationError(
                "MOMENTA_YOUTUBE_API_KEY is not set. Copy .env.example to .env and "
                "provide a YouTube Data API v3 key."
            )
        return self.youtube_api_key.get_secret_value()


class AppConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    collection: CollectionConfig = Field(default_factory=CollectionConfig)
    transcription: TranscriptionConfig = Field(default_factory=TranscriptionConfig)
    timestamps: TimestampConfig = Field(default_factory=TimestampConfig)
    semantic: SemanticConfig = Field(default_factory=SemanticConfig)
    engagement: EngagementConfig = Field(default_factory=EngagementConfig)
    replay: ReplayConfig = Field(default_factory=ReplayConfig)
    aggregation: AggregationConfig = Field(default_factory=AggregationConfig)
    compilation: CompilationConfig = Field(default_factory=CompilationConfig)
    reporting: ReportingConfig = Field(default_factory=ReportingConfig)


def load_config(path: Path | None) -> AppConfig:
    if path is None:
        return AppConfig()
    if not path.exists():
        raise ConfigurationError(f"configuration file not found: {path}")
    try:
        data: Any = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        return AppConfig.model_validate(data)
    except (yaml.YAMLError, ValueError) as exc:
        raise ConfigurationError(f"invalid configuration in {path}: {exc}") from exc


def fingerprint(*parts: Any) -> str:
    """Stable hash of objects (pydantic models, dicts, strings) for cache keys."""
    normalized = [p.model_dump(mode="json") if isinstance(p, BaseModel) else p for p in parts]
    blob = json.dumps(normalized, sort_keys=True, default=str, ensure_ascii=False)
    return hashlib.sha256(blob.encode()).hexdigest()[:16]
