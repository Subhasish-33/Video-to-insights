"""Pydantic schemas for API requests and responses."""

from __future__ import annotations

from pydantic import BaseModel, Field


class IngestRequest(BaseModel):
    """Payload for creating or loading an indexed video corpus."""

    url: str = Field(..., description="YouTube URL to ingest")


class IngestResponse(BaseModel):
    """Response returned by the ingestion endpoint."""

    video_id: str
    chunks_count: int
    cached: bool
    title: str | None = None
    duration_seconds: float | None = None


class QueryRequest(BaseModel):
    """Payload for searching timestamped chunks for a video."""

    video_id: str
    query: str = Field(..., min_length=1, description="Natural language query")


class QueryResult(BaseModel):
    """Single ranked answer span for a query."""

    rank: int
    start_time: float
    end_time: float
    timestamp_label: str
    snippet: str
    jump_link: str
    retrieval_method: str


class QueryResponse(BaseModel):
    """Search response containing timestamp-level matches."""

    results: list[QueryResult]


class ClipRequest(BaseModel):
    """Payload for generating a downloadable clip for a time range."""

    video_id: str
    start_time: float = Field(..., ge=0)
    end_time: float = Field(..., gt=0)


class ClipResponse(BaseModel):
    """Response containing generated clip metadata."""

    video_id: str
    start_time: float
    end_time: float
    clip_url: str
    filename: str
