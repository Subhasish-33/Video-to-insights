"""FastAPI server exposing ingestion and query APIs."""

from __future__ import annotations

from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles

from .clipper import CLIP_DIR, generate_clip
from .ingestion import ingest_video, load_cached_video
from .models import (
    ClipRequest,
    ClipResponse,
    IngestRequest,
    IngestResponse,
    QueryRequest,
    QueryResponse,
    QueryResult,
)
from .retrieval import query_video


app = FastAPI(title="Video-to-Insight API", version="1.0.0")
app.mount("/clips", StaticFiles(directory=str(CLIP_DIR)), name="clips")
VIDEO_STORE: dict[str, dict] = {}


@app.get("/health")
def health_check() -> dict[str, str]:
    """Basic health endpoint."""
    return {"status": "ok"}


@app.post("/ingest", response_model=IngestResponse)
def ingest_endpoint(payload: IngestRequest) -> IngestResponse:
    """Ingest a YouTube URL into cached transcript search indexes."""
    try:
        video_data = ingest_video(payload.url)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Ingestion failed: {exc}") from exc

    VIDEO_STORE[video_data["video_id"]] = video_data
    return IngestResponse(
        video_id=video_data["video_id"],
        chunks_count=len(video_data["chunks"]),
        cached=bool(video_data.get("cached", False)),
        title=video_data.get("title"),
        duration_seconds=video_data.get("duration_seconds"),
    )


@app.post("/query", response_model=QueryResponse)
def query_endpoint(payload: QueryRequest) -> QueryResponse:
    """Run timestamp-level semantic search on an ingested video."""
    video_data = VIDEO_STORE.get(payload.video_id)
    if not video_data:
        video_data = load_cached_video(payload.video_id)
        if not video_data:
            raise HTTPException(
                status_code=404,
                detail=f"Video '{payload.video_id}' not found. Call /ingest first.",
            )
        VIDEO_STORE[payload.video_id] = video_data

    try:
        results = query_video(video_data, payload.query, top_k=3)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Query failed: {exc}") from exc
    return QueryResponse(results=[QueryResult(**item) for item in results])


@app.post("/clip", response_model=ClipResponse)
def clip_endpoint(payload: ClipRequest) -> ClipResponse:
    """Generate a downloadable MP4 clip for the given timestamp range."""
    if payload.end_time <= payload.start_time:
        raise HTTPException(status_code=400, detail="end_time must be greater than start_time.")
    try:
        _, filename = generate_clip(
            video_id=payload.video_id,
            start_time=payload.start_time,
            end_time=payload.end_time,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Clip generation failed: {exc}") from exc

    return ClipResponse(
        video_id=payload.video_id,
        start_time=payload.start_time,
        end_time=payload.end_time,
        clip_url=f"/clips/{filename}",
        filename=filename,
    )
