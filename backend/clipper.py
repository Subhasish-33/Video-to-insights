"""Clip generation utilities using yt-dlp + moviepy."""

from __future__ import annotations

import re
from pathlib import Path

from moviepy.video.io.VideoFileClip import VideoFileClip
from yt_dlp import YoutubeDL


PROJECT_ROOT = Path(__file__).resolve().parents[1]
VIDEO_DIR = PROJECT_ROOT / "cache" / "videos"
CLIP_DIR = PROJECT_ROOT / "cache" / "clips"
VIDEO_DIR.mkdir(parents=True, exist_ok=True)
CLIP_DIR.mkdir(parents=True, exist_ok=True)


def _safe_stem(value: str) -> str:
    return re.sub(r"[^a-zA-Z0-9_-]+", "_", value).strip("_") or "clip"


def _source_video_path(video_id: str) -> Path:
    """Resolve canonical source video cache path."""
    return VIDEO_DIR / f"{video_id}.mp4"


def download_video(video_id: str) -> Path:
    """Download the source YouTube video to local cache if needed."""
    path = _source_video_path(video_id)
    if path.exists() and path.stat().st_size > 0:
        return path

    url = f"https://www.youtube.com/watch?v={video_id}"
    ydl_opts = {
        "format": "mp4/bestvideo+bestaudio/best",
        "outtmpl": str(path.with_suffix(".%(ext)s")),
        "merge_output_format": "mp4",
        "quiet": True,
        "noplaylist": True,
    }
    with YoutubeDL(ydl_opts) as ydl:
        ydl.download([url])

    if not path.exists():
        candidates = sorted(VIDEO_DIR.glob(f"{video_id}.*"))
        if not candidates:
            raise FileNotFoundError("Failed to download source video for clip generation.")
        return candidates[0]
    return path


def generate_clip(video_id: str, start_time: float, end_time: float) -> tuple[Path, str]:
    """Generate or reuse a local MP4 clip for a requested time range."""
    if end_time <= start_time:
        raise ValueError("end_time must be greater than start_time.")

    start_s = int(max(0, start_time))
    end_s = int(max(start_s + 1, end_time))
    clip_name = f"{_safe_stem(video_id)}_{start_s}_{end_s}.mp4"
    clip_path = CLIP_DIR / clip_name
    if clip_path.exists() and clip_path.stat().st_size > 0:
        return clip_path, clip_name

    source_path = download_video(video_id)
    with VideoFileClip(str(source_path)) as video:
        bounded_start = max(0.0, min(float(start_s), float(video.duration)))
        bounded_end = max(bounded_start + 1.0, min(float(end_s), float(video.duration)))
        sub = video.subclip(bounded_start, bounded_end)
        sub.write_videofile(
            str(clip_path),
            codec="libx264",
            audio_codec="aac",
            logger=None,
        )
        sub.close()
    return clip_path, clip_name
