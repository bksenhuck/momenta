from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class CollectionConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    # Filters out Shorts/trailers: podcast episodes are usually > 10 min.
    min_duration_seconds: int = Field(default=600, ge=0)
    max_comments_per_video: int = Field(default=2000, ge=1)
    comment_order: Literal["relevance", "time"] = "relevance"
    # Threads whose total replies exceed the embedded ones (max 5) get an extra fetch.
    fetch_all_replies: bool = True
    max_reply_threads_per_video: int = Field(default=200, ge=0)
    max_replies_per_thread: int = Field(default=500, ge=1)
    # Quota unit budget per run (default daily quota: 10,000).
    quota_budget: int = Field(default=9000, ge=1)
    # Re-collect comments when the saved copy is older than this (None = never).
    refresh_after_hours: float | None = None
    max_attempts: int = Field(default=5, ge=1)
