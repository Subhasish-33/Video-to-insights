"""Streamlit UI for timestamp-level video insight search."""

from __future__ import annotations

import os
from html import escape

import requests
import streamlit as st


BACKEND_URL = os.getenv("VIDEO_INSIGHT_BACKEND_URL", "http://127.0.0.1:8000")


def _highlight_query_terms(text: str, query: str) -> str:
    """Lightweight term highlighting for result snippets."""
    highlighted = text
    for term in {t.strip().lower() for t in query.split() if t.strip()}:
        if len(term) < 3:
            continue
        highlighted = highlighted.replace(term, f"**{term}**")
        highlighted = highlighted.replace(term.capitalize(), f"**{term.capitalize()}**")
        highlighted = highlighted.replace(term.upper(), f"**{term.upper()}**")
    return highlighted


def _inject_styles() -> None:
    """Inject custom styling to make the UI visually richer."""
    st.markdown(
        """
        <style>
        .stApp {
            background: radial-gradient(circle at 20% -10%, #1f2a44 0%, #0b0f19 45%, #070a12 100%);
        }
        .hero-card {
            border: 1px solid rgba(120, 150, 255, 0.25);
            background: linear-gradient(135deg, rgba(80, 120, 255, 0.18), rgba(30, 41, 59, 0.2));
            border-radius: 16px;
            padding: 22px 24px;
            margin-bottom: 14px;
            backdrop-filter: blur(6px);
        }
        .hero-title {
            font-size: 1.9rem;
            font-weight: 800;
            letter-spacing: -0.02em;
            margin-bottom: 0.25rem;
            color: #e5ecff;
        }
        .hero-sub {
            color: #b7c3e8;
            margin-bottom: 0;
        }
        .meta-chip {
            display: inline-block;
            border-radius: 999px;
            padding: 0.3rem 0.75rem;
            margin: 0.12rem 0.25rem 0.12rem 0;
            border: 1px solid rgba(131, 160, 255, 0.35);
            color: #dbe6ff;
            background: rgba(66, 84, 130, 0.35);
            font-size: 0.82rem;
            font-weight: 600;
        }
        .result-card {
            border: 1px solid rgba(117, 137, 184, 0.35);
            border-radius: 14px;
            padding: 14px 16px 16px 16px;
            margin-bottom: 14px;
            background: rgba(15, 22, 36, 0.78);
            box-shadow: 0 12px 30px rgba(0, 0, 0, 0.25);
        }
        .result-header {
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 8px;
            margin-bottom: 8px;
        }
        .timestamp-pill {
            border-radius: 999px;
            padding: 0.25rem 0.7rem;
            background: rgba(81, 137, 255, 0.25);
            color: #dce8ff;
            border: 1px solid rgba(122, 160, 255, 0.45);
            font-size: 0.82rem;
            font-weight: 700;
        }
        .method-badge {
            border-radius: 999px;
            padding: 0.2rem 0.65rem;
            background: rgba(16, 185, 129, 0.18);
            border: 1px solid rgba(52, 211, 153, 0.45);
            color: #bff3df;
            font-size: 0.76rem;
            font-weight: 700;
            text-transform: uppercase;
        }
        .snippet {
            line-height: 1.55;
            color: #edf2ff;
            margin-top: 0.45rem;
            margin-bottom: 0.7rem;
            font-size: 0.97rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _render_result_card(result: dict, query: str) -> None:
    """Render one search result in a polished card format."""
    highlighted_snippet = _highlight_query_terms(result["snippet"], query)
    st.markdown(
        (
            "<div class='result-card'>"
            "<div class='result-header'>"
            f"<span class='timestamp-pill'>{escape(result['timestamp_label'])}</span>"
            f"<span class='method-badge'>{escape(result['retrieval_method'])}</span>"
            "</div>"
            f"<div class='snippet'>{highlighted_snippet}</div>"
            f"<a href='{escape(result['jump_link'])}' target='_blank'>Jump to this moment →</a>"
            "</div>"
        ),
        unsafe_allow_html=True,
    )


def ingest_video(url: str) -> dict:
    """Call backend ingest endpoint."""
    response = requests.post(f"{BACKEND_URL}/ingest", json={"url": url}, timeout=120)
    response.raise_for_status()
    return response.json()


def search_video(video_id: str, query: str) -> dict:
    """Call backend query endpoint."""
    response = requests.post(
        f"{BACKEND_URL}/query",
        json={"video_id": video_id, "query": query},
        timeout=120,
    )
    response.raise_for_status()
    return response.json()


def create_clip(video_id: str, start_time: float, end_time: float) -> dict:
    """Call backend clip generation endpoint."""
    response = requests.post(
        f"{BACKEND_URL}/clip",
        json={
            "video_id": video_id,
            "start_time": start_time,
            "end_time": end_time,
        },
        timeout=300,
    )
    response.raise_for_status()
    return response.json()


def main() -> None:
    """Render Streamlit application."""
    st.set_page_config(page_title="Video-to-Insight", page_icon="🎬", layout="wide")
    _inject_styles()

    st.markdown(
        """
        <div class="hero-card">
            <div class="hero-title">🎬 Video-to-Insight</div>
            <p class="hero-sub">
                Timestamp-level semantic retrieval over YouTube transcripts.
                Ask natural language questions, get exact moments instantly.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if "video_id" not in st.session_state:
        st.session_state.video_id = None
        st.session_state.video_title = None
        st.session_state.duration_seconds = None
        st.session_state.chunks_count = None
    if "query_results" not in st.session_state:
        st.session_state.query_results = []
    if "last_query" not in st.session_state:
        st.session_state.last_query = ""

    with st.container(border=True):
        st.markdown("#### 1) Load a Video")
        col_a, col_b = st.columns([5, 1.2])
        with col_a:
            url = st.text_input(
                "YouTube URL",
                placeholder="https://www.youtube.com/watch?v=...",
                label_visibility="collapsed",
            )
        with col_b:
            load_clicked = st.button("Load Video", type="primary", use_container_width=True)

    if load_clicked:
        if not url.strip():
            st.warning("Please enter a YouTube URL first.")
        else:
            with st.spinner("Ingesting transcript and building indexes..."):
                try:
                    ingest_data = ingest_video(url.strip())
                except requests.HTTPError as exc:
                    st.error(f"Failed to ingest video: {exc.response.text}")
                except Exception as exc:
                    st.error(f"Failed to ingest video: {exc}")
                else:
                    st.session_state.video_id = ingest_data["video_id"]
                    st.session_state.video_title = ingest_data.get("title")
                    st.session_state.duration_seconds = ingest_data.get("duration_seconds")
                    st.session_state.chunks_count = ingest_data["chunks_count"]
                    st.session_state.query_results = []
                    st.session_state.last_query = ""
                    cache_flag = "cache hit" if ingest_data.get("cached") else "fresh ingest"
                    st.success(f"Video loaded successfully ({cache_flag}).")

    if st.session_state.video_id:
        st.markdown("#### Loaded Video")
        st.markdown(
            (
                f"<span class='meta-chip'>Video ID: {escape(st.session_state.video_id)}</span>"
                f"<span class='meta-chip'>Duration: {int(st.session_state.duration_seconds or 0)}s</span>"
                f"<span class='meta-chip'>Chunks Indexed: {int(st.session_state.chunks_count or 0)}</span>"
            ),
            unsafe_allow_html=True,
        )
        st.write(f"**Title:** {st.session_state.video_title or 'Unknown'}")

        with st.container(border=True):
            st.markdown("#### 2) Ask a Question")
            q_col, b_col = st.columns([5, 1.2])
            with q_col:
                query = st.text_input(
                    "Ask a question about this video",
                    placeholder="Where does he talk about startups?",
                    label_visibility="collapsed",
                )
            with b_col:
                search_clicked = st.button("Search", use_container_width=True)

        if search_clicked:
            if not query.strip():
                st.warning("Please enter a query.")
            else:
                with st.spinner("Searching timestamp-level matches..."):
                    try:
                        data = search_video(st.session_state.video_id, query.strip())
                    except requests.HTTPError as exc:
                        st.error(f"Search failed: {exc.response.text}")
                        return
                    except Exception as exc:
                        st.error(f"Search failed: {exc}")
                        return

                results = data.get("results", [])
                st.session_state.last_query = query.strip()
                st.session_state.query_results = results
                if not results:
                    st.info("No matching segments found.")
                    return

        if st.session_state.query_results:
            st.markdown("#### 3) Top Matches")
            st.caption(f"Showing {len(st.session_state.query_results)} best segments for: `{st.session_state.last_query}`")
            for result in st.session_state.query_results:
                _render_result_card(result, st.session_state.last_query)
                clip_button_key = f"clip_{result['rank']}_{result['start_time']}_{result['end_time']}"
                if st.button("Generate downloadable clip", key=clip_button_key):
                    with st.spinner("Generating clip... this can take a bit on first run"):
                        try:
                            clip_data = create_clip(
                                st.session_state.video_id,
                                float(result["start_time"]),
                                float(result["end_time"]),
                            )
                        except requests.HTTPError as exc:
                            st.error(f"Clip generation failed: {exc.response.text}")
                        except Exception as exc:
                            st.error(f"Clip generation failed: {exc}")
                        else:
                            full_clip_url = f"{BACKEND_URL}{clip_data['clip_url']}"
                            st.success("Clip ready.")
                            st.markdown(f"[Download clip →]({full_clip_url})")


if __name__ == "__main__":
    main()
