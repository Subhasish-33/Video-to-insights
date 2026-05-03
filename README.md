# Video-to-Insight

Production-grade timestamp-level semantic search over YouTube videos.  
Users provide a YouTube URL and natural-language query, and the system returns exact time ranges, snippets, and jump links.

## Why This Architecture

- Semantic retrieval alone can miss exact phrases, so the system uses hybrid retrieval (FAISS + BM25) merged with RRF to improve recall.
- Cross-encoder reranking is applied only to shortlisted candidates, which boosts precision without making first-pass retrieval too slow.
- Sliding-window chunking with overlap prevents answer fragmentation at chunk boundaries.
- FAISS `IndexFlatL2` gives exact kNN for MVP; upgrading to IVF is the clear scale path.
- Disk caching keyed by `video_id` keeps repeat query flows fast by skipping full re-ingestion.

## Project Structure

```
video_insight/
├── backend/
│   ├── main.py
│   ├── ingestion.py
│   ├── retrieval.py
│   ├── models.py
│   └── utils.py
├── frontend/
│   └── app.py
├── cache/
├── requirements.txt
└── README.md
```

## Pipeline

### Ingestion
1. Parse YouTube URL and extract `video_id`
2. Fetch transcript with timestamps (`youtube-transcript-api`)
3. Fallback to auto-captions via `yt-dlp` JSON3 when transcript is unavailable
4. Chunk transcript using sliding windows (45s chunk, 10s overlap by default)
5. Embed each chunk using `sentence-transformers/all-MiniLM-L6-v2`
6. Build FAISS `IndexFlatL2`
7. Build BM25 index over same chunk corpus
8. Cache transcript chunks + embeddings + FAISS bytes + BM25 token corpus to `cache/{video_id}.pkl`

### Query
1. Encode query and search FAISS top-k
2. Run BM25 keyword search top-k
3. Merge rankings with Reciprocal Rank Fusion:
   - `score = Σ 1 / (k + rank_i)`, with `k = 60`
4. Re-rank merged shortlist with `cross-encoder/ms-marco-MiniLM-L-6-v2`
5. Return top-3: timestamps, snippet, jump link, retrieval method (`semantic`, `keyword`, `both`)

## API Contracts

### `POST /ingest`
Request:
```json
{ "url": "https://www.youtube.com/watch?v=..." }
```

Response:
```json
{
  "video_id": "abc123xyz90",
  "chunks_count": 42,
  "cached": false,
  "title": "Video title",
  "duration_seconds": 1240.0
}
```

### `POST /query`
Request:
```json
{
  "video_id": "abc123xyz90",
  "query": "Where does he talk about startups?"
}
```

### `POST /clip`
Request:
```json
{
  "video_id": "abc123xyz90",
  "start_time": 134,
  "end_time": 167
}
```

Response:
```json
{
  "video_id": "abc123xyz90",
  "start_time": 134,
  "end_time": 167,
  "clip_url": "/clips/abc123xyz90_134_167.mp4",
  "filename": "abc123xyz90_134_167.mp4"
}
```

Response:
```json
{
  "results": [
    {
      "rank": 1,
      "start_time": 134.0,
      "end_time": 167.0,
      "timestamp_label": "02:14 – 02:47",
      "snippet": "...",
      "jump_link": "https://youtu.be/abc123xyz90?t=134",
      "retrieval_method": "both"
    }
  ]
}
```

## Setup

1. Create and activate a virtual environment
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

## Run Backend (FastAPI)

From `video_insight/`:

```bash
uvicorn backend.main:app --reload --host 0.0.0.0 --port 8000
```

Health check:

```bash
curl http://127.0.0.1:8000/health
```

## Run Frontend (Streamlit)

From `video_insight/`:

```bash
streamlit run frontend/app.py
```

Optional backend URL override:

```bash
export VIDEO_INSIGHT_BACKEND_URL=http://127.0.0.1:8000
```

## Notes for Production Hardening

- Move model loading to startup hooks and warm model cache before serving traffic.
- Add request-level timeouts and async worker queue for heavy ingestion jobs.
- Add persistence layer for multi-video corpora and metadata.
- Add observability (structured logs, metrics, tracing).
- Upgrade FAISS index to IVF/HNSW for larger transcript corpora.

## Stretch Goals (Not Yet Implemented)

- Multi-video federated retrieval
- LLM answer synthesis with timestamp citations
- Speaker diarization with `pyannote.audio`
