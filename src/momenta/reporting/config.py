from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

ReportFormat = Literal["html", "json", "csv"]


def _default_formats() -> list[ReportFormat]:
    return ["html", "json", "csv"]


class ReportingConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    formats: list[ReportFormat] = Field(default_factory=_default_formats)
    max_representative_comments: int = Field(default=3, ge=0)
