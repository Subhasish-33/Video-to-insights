"""Ingestion pipeline for transcript fetching, chunking, and indexing."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import faiss
import joblib
import numpy as np
import requests
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer
from youtube_transcript_api import YouTubeTranscriptApi
from youtube_transcript_api._errors import NoTranscriptFound, TranscriptsDisabled
from yt_dlp import YoutubeDL

from .utils import parse_youtube_video_id, tokenize_for_bm25


DEFAULT_CHUNK_SECONDS = 45.0
DEFAULT_OVERLAP_SECONDS = 10.0

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CACHE_DIR = PROJECT_ROOT / "cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)

_EMBEDDER: SentenceTransformer | None = None


def _yt_dlp_opts() -> dict[str, Any]:
    """Build yt-dlp options resilient to broken env proxy config."""
    return {
        "quiet": True,
        "skip_download": True,
        # Force direct connection; some environments inject invalid proxies.
        "proxy": "",
        "nocheckcertificate": True,
    }


def get_embedder() -> SentenceTransformer:
    """Load and memoize sentence-transformer embedding model."""
    global _EMBEDDER
    if _EMBEDDER is None:
        _EMBEDDER = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    return _EMBEDDER


def _get_video_metadata(video_id: str) -> dict[str, Any]:
    """Fetch lightweight metadata from YouTube without downloading media."""
    with YoutubeDL(_yt_dlp_opts()) as ydl:
        info = ydl.extract_info(f"https://www.youtube.com/watch?v={video_id}", download=False)
    return {
        "title": info.get("title"),
        "duration_seconds": float(info.get("duration") or 0.0),
    }


def _extract_json3_caption_url(info: dict[str, Any]) -> str | None:
    """Pull an English subtitle URL from yt-dlp metadata when available."""
    for key in ("subtitles", "automatic_captions"):
        language_map = info.get(key) or {}
        for lang in ("en", "en-US", "en-GB"):
            tracks = language_map.get(lang) or []
            for track in tracks:
                url = track.get("url")
                if not url:
                    continue
                if "fmt=json3" in url:
                    return url
                if "?" in url:
                    return f"{url}&fmt=json3"
                return f"{url}?fmt=json3"
    return None


def _fetch_transcript_from_json3(video_id: str) -> list[dict[str, Any]]:
    """Fallback transcript extraction from YouTube JSON3 subtitle tracks."""
    with YoutubeDL(_yt_dlp_opts()) as ydl:
        info = ydl.extract_info(f"https://www.youtube.com/watch?v={video_id}", download=False)
    json3_url = _extract_json3_caption_url(info)
    if not json3_url:
        raise ValueError("No subtitle track found via yt-dlp fallback.")

    session = requests.Session()
    session.trust_env = False
    response = session.get(json3_url, timeout=30)
    response.raise_for_status()
    payload = response.json()

    segments: list[dict[str, Any]] = []
    for event in payload.get("events", []):
        start_ms = event.get("tStartMs")
        duration_ms = event.get("dDurationMs", 0)
        segs = event.get("segs")
        if start_ms is None or not segs:
            continue
        text = "".join(s.get("utf8", "") for s in segs).strip()
        if not text:
            continue
        segments.append(
            {
                "start": float(start_ms) / 1000.0,
                "duration": float(duration_ms) / 1000.0,
                "text": text.replace("\n", " ").strip(),
            }
        )
    if not segments:
        raise ValueError("Fallback subtitle JSON did not contain transcript segments.")
    return segments


def fetch_transcript_with_timestamps(video_id: str) -> list[dict[str, Any]]:
    """Fetch timestamped transcript with graceful fallback to auto-captions."""
    primary_error: Exception | None = None
    try:
        api = YouTubeTranscriptApi()
        fetched = api.fetch(video_id, languages=["en"])
        rows: list[dict[str, Any]] = []
        for item in fetched:
            # Compatible with dict-like and object-like transcript item shapes.
            if isinstance(item, dict):
                text = str(item.get("text", "")).strip()
                start = float(item.get("start", 0.0))
                duration = float(item.get("duration", 0.0))
            else:
                text = str(getattr(item, "text", "")).strip()
                start = float(getattr(item, "start", 0.0))
                duration = float(getattr(item, "duration", 0.0))
            if text:
                rows.append({"text": text, "start": start, "duration": duration})
        if rows:
            return rows
        raise ValueError("youtube-transcript-api returned no transcript rows.")
    except (NoTranscriptFound, TranscriptsDisabled, Exception) as exc:
        primary_error = exc

    try:
        return _fetch_transcript_from_json3(video_id)
    except Exception as fallback_exc:
        raise ValueError(
            "Unable to fetch transcript from youtube-transcript-api or yt-dlp fallback. "
            f"Primary error: {primary_error}; Fallback error: {fallback_exc}"
        ) from fallback_exc


def chunk_transcript(
    video_id: str,
    transcript: list[dict[str, Any]],
    chunk_seconds: float = DEFAULT_CHUNK_SECONDS,
    overlap_seconds: float = DEFAULT_OVERLAP_SECONDS,
) -> list[dict[str, Any]]:
    """Build overlapping transcript chunks using a sliding time window."""
    if chunk_seconds <= overlap_seconds:
        raise ValueError("chunk_seconds must be greater than overlap_seconds.")
    if not transcript:
        raise ValueError("Transcript is empty.")

    enriched = []
    for seg in transcript:
        start = float(seg.get("start", 0.0))
        duration = float(seg.get("duration", 0.0))
        end = start + max(duration, 0.0)
        text = str(seg.get("text", "")).strip()
        if text:
            enriched.append({"start": start, "end": end, "text": text})
    if not enriched:
        raise ValueError("Transcript contains no usable text.")

    max_end = max(item["end"] for item in enriched)
    step = chunk_seconds - overlap_seconds

    chunks: list[dict[str, Any]] = []
    window_start = 0.0
    chunk_idx = 0
    while window_start < max_end:
        window_end = min(window_start + chunk_seconds, max_end)
        texts = [
            s["text"]
            for s in enriched
            if s["start"] < window_end and s["end"] > window_start
        ]
        if texts:
            chunks.append(
                {
                    "chunk_id": f"{video_id}_{chunk_idx:04d}",
                    "start_time": float(window_start),
                    "end_time": float(window_end),
                    "text": " ".join(texts).strip(),
                }
            )
            chunk_idx += 1
        window_start += step

    if not chunks:
        raise ValueError("No chunks produced from transcript.")
    return chunks


def _build_indices(chunks: list[dict[str, Any]]) -> tuple[np.ndarray, faiss.Index, BM25Okapi, list[list[str]]]:
    """Create embedding matrix, FAISS index, BM25 model, and tokenized corpus."""
    texts = [chunk["text"] for chunk in chunks]
    embeddings = get_embedder().encode(texts, normalize_embeddings=False)
    embedding_matrix = np.asarray(embeddings, dtype=np.float32)

    dim = embedding_matrix.shape[1]
    faiss_index = faiss.IndexFlatL2(dim)
    faiss_index.add(embedding_matrix)

    tokenized_corpus = [tokenize_for_bm25(text) for text in texts]
    bm25_index = BM25Okapi(tokenized_corpus)

    return embedding_matrix, faiss_index, bm25_index, tokenized_corpus


def _cache_path(video_id: str) -> Path:
    """Resolve cache file path for a given video id."""
    return CACHE_DIR / f"{video_id}.pkl"


def load_cached_video(video_id: str) -> dict[str, Any] | None:
    """Load video corpus from disk cache if it exists."""
    path = _cache_path(video_id)
    if not path.exists():
        return None

    cached = joblib.load(path)
    cached["faiss_index"] = faiss.deserialize_index(cached["faiss_index_bytes"])
    cached["bm25_index"] = BM25Okapi(cached["tokenized_corpus"])
    return cached


def _save_cached_video(payload: dict[str, Any]) -> None:
    """Persist ingest artifacts to disk."""
    to_store = {
        "video_id": payload["video_id"],
        "title": payload.get("title"),
        "duration_seconds": payload.get("duration_seconds"),
        "chunks": payload["chunks"],
        "embeddings": payload["embeddings"],
        "tokenized_corpus": payload["tokenized_corpus"],
        "faiss_index_bytes": faiss.serialize_index(payload["faiss_index"]),
    }
    joblib.dump(to_store, _cache_path(payload["video_id"]))


def ingest_video(url: str) -> dict[str, Any]:
    """Ingest a YouTube video into searchable transcript indices."""
    video_id = parse_youtube_video_id(url)
    cached = load_cached_video(video_id)
    if cached:
        cached["cached"] = True
        return cached

    try:
        metadata = _get_video_metadata(video_id)
    except Exception:
        metadata = {"title": None, "duration_seconds": None}
    transcript = fetch_transcript_with_timestamps(video_id)
    chunks = chunk_transcript(video_id, transcript)
    embeddings, faiss_index, bm25_index, tokenized_corpus = _build_indices(chunks)

    payload = {
        "video_id": video_id,
        "title": metadata.get("title"),
        "duration_seconds": metadata.get("duration_seconds"),
        "chunks": chunks,
        "embeddings": embeddings,
        "faiss_index": faiss_index,
        "bm25_index": bm25_index,
        "tokenized_corpus": tokenized_corpus,
        "cached": False,
    }
    _save_cached_video(payload)
    return payload


def export_debug_json(video_id: str) -> str:
    """Optional debug helper to inspect cached chunk boundaries quickly."""
    cached = load_cached_video(video_id)
    if not cached:
        raise FileNotFoundError(f"No cache for video_id={video_id}")
    return json.dumps(cached["chunks"][:10], indent=2)
