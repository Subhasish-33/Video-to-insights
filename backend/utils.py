"""Utility helpers for YouTube parsing and timestamp formatting."""

from __future__ import annotations

import re
from datetime import timedelta
from urllib.parse import parse_qs, urlparse


YOUTUBE_ID_PATTERN = re.compile(r"^[a-zA-Z0-9_-]{11}$")


def parse_youtube_video_id(url_or_id: str) -> str:
    """Extract and validate a YouTube video ID from a URL or raw ID."""
    candidate = url_or_id.strip()
    if YOUTUBE_ID_PATTERN.match(candidate):
        return candidate

    parsed = urlparse(candidate)
    host = parsed.netloc.lower().replace("www.", "")
    path = parsed.path.strip("/")

    if host in {"youtube.com", "m.youtube.com"}:
        if path == "watch":
            video_id = parse_qs(parsed.query).get("v", [None])[0]
            if video_id and YOUTUBE_ID_PATTERN.match(video_id):
                return video_id
        elif path.startswith("shorts/"):
            video_id = path.split("/", 1)[1]
            if YOUTUBE_ID_PATTERN.match(video_id):
                return video_id
        elif path.startswith("embed/"):
            video_id = path.split("/", 1)[1]
            if YOUTUBE_ID_PATTERN.match(video_id):
                return video_id
    elif host == "youtu.be":
        video_id = path.split("/", 1)[0]
        if YOUTUBE_ID_PATTERN.match(video_id):
            return video_id

    raise ValueError("Invalid YouTube URL or video ID.")


def format_timestamp(seconds: float) -> str:
    """Format seconds into MM:SS (or HH:MM:SS for long videos)."""
    total_seconds = max(0, int(seconds))
    delta = timedelta(seconds=total_seconds)
    hours, rem = divmod(int(delta.total_seconds()), 3600)
    minutes, secs = divmod(rem, 60)
    if hours > 0:
        return f"{hours:02d}:{minutes:02d}:{secs:02d}"
    return f"{minutes:02d}:{secs:02d}"


def format_timestamp_range(start_time: float, end_time: float) -> str:
    """Format a timestamp range label suitable for UI rendering."""
    return f"{format_timestamp(start_time)} – {format_timestamp(end_time)}"


def make_jump_link(video_id: str, start_seconds: float) -> str:
    """Create a YouTube jump link to an exact second."""
    return f"https://youtu.be/{video_id}?t={max(0, int(start_seconds))}"


def tokenize_for_bm25(text: str) -> list[str]:
    """Tokenize text into lowercase alphanumeric terms for BM25."""
    return re.findall(r"\b[a-z0-9']+\b", text.lower())
