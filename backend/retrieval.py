"""Hybrid retrieval layer: FAISS + BM25 + RRF + cross-encoder reranking."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from sentence_transformers import CrossEncoder

from .ingestion import get_embedder
from .utils import format_timestamp_range, make_jump_link, tokenize_for_bm25


RRF_K = 60
SEMANTIC_TOP_K = 10
KEYWORD_TOP_K = 10
RERANK_TOP_N = 20

_CROSS_ENCODER: CrossEncoder | None = None


def get_cross_encoder() -> CrossEncoder:
    """Load and memoize cross-encoder used for reranking."""
    global _CROSS_ENCODER
    if _CROSS_ENCODER is None:
        _CROSS_ENCODER = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
    return _CROSS_ENCODER


@dataclass
class Candidate:
    """Intermediate candidate record for retrieval and reranking."""

    index: int
    semantic_rank: int | None = None
    keyword_rank: int | None = None
    rrf_score: float = 0.0
    cross_score: float = 0.0

    @property
    def retrieval_method(self) -> str:
        if self.semantic_rank is not None and self.keyword_rank is not None:
            return "both"
        if self.semantic_rank is not None:
            return "semantic"
        return "keyword"


def reciprocal_rank_fusion(semantic_indices: list[int], keyword_indices: list[int], k: int = RRF_K) -> dict[int, Candidate]:
    """Merge ranked lists with Reciprocal Rank Fusion: sum(1 / (k + rank))."""
    merged: dict[int, Candidate] = {}

    for rank, idx in enumerate(semantic_indices, start=1):
        candidate = merged.setdefault(idx, Candidate(index=idx))
        candidate.semantic_rank = rank
        candidate.rrf_score += 1.0 / (k + rank)

    for rank, idx in enumerate(keyword_indices, start=1):
        candidate = merged.setdefault(idx, Candidate(index=idx))
        candidate.keyword_rank = rank
        candidate.rrf_score += 1.0 / (k + rank)

    return merged


def _semantic_search(video_data: dict[str, Any], query: str, top_k: int) -> list[int]:
    """Get top-k chunk indices from FAISS semantic search."""
    query_emb = get_embedder().encode([query], normalize_embeddings=False)
    query_emb = np.asarray(query_emb, dtype=np.float32)
    _, indices = video_data["faiss_index"].search(query_emb, top_k)
    return [int(i) for i in indices[0] if i >= 0]


def _keyword_search(video_data: dict[str, Any], query: str, top_k: int) -> list[int]:
    """Get top-k chunk indices from BM25; gracefully handle zero-signal queries."""
    tokenized_query = tokenize_for_bm25(query)
    if not tokenized_query:
        return []
    scores = np.asarray(video_data["bm25_index"].get_scores(tokenized_query), dtype=np.float32)
    if scores.size == 0:
        return []

    sorted_indices = np.argsort(scores)[::-1]
    non_zero = [int(idx) for idx in sorted_indices if scores[idx] > 0][:top_k]
    if non_zero:
        return non_zero

    # Graceful fallback: return top-k even when BM25 scores are all zero.
    return [int(idx) for idx in sorted_indices[:top_k]]


def _rerank_candidates(
    query: str,
    merged_candidates: dict[int, Candidate],
    chunks: list[dict[str, Any]],
    top_n: int,
) -> list[Candidate]:
    """Run cross-encoder reranking after RRF shortlist creation."""
    shortlist = sorted(merged_candidates.values(), key=lambda c: c.rrf_score, reverse=True)[:top_n]
    if not shortlist:
        return []

    pairs = [(query, chunks[c.index]["text"]) for c in shortlist]
    scores = get_cross_encoder().predict(pairs)
    for cand, score in zip(shortlist, scores):
        cand.cross_score = float(score)

    return sorted(shortlist, key=lambda c: c.cross_score, reverse=True)


def query_video(video_data: dict[str, Any], query: str, top_k: int = 3) -> list[dict[str, Any]]:
    """Search an ingested video and return top timestamped spans."""
    chunks = video_data["chunks"]
    semantic_indices = _semantic_search(video_data, query, SEMANTIC_TOP_K)
    keyword_indices = _keyword_search(video_data, query, KEYWORD_TOP_K)
    merged = reciprocal_rank_fusion(semantic_indices, keyword_indices, k=RRF_K)

    reranked = _rerank_candidates(query, merged, chunks, top_n=RERANK_TOP_N)
    results: list[dict[str, Any]] = []

    for rank, candidate in enumerate(reranked[:top_k], start=1):
        chunk = chunks[candidate.index]
        start_time = float(chunk["start_time"])
        end_time = float(chunk["end_time"])
        results.append(
            {
                "rank": rank,
                "start_time": start_time,
                "end_time": end_time,
                "timestamp_label": format_timestamp_range(start_time, end_time),
                "snippet": chunk["text"],
                "jump_link": make_jump_link(video_data["video_id"], start_time),
                "retrieval_method": candidate.retrieval_method,
            }
        )
    return results
