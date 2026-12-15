# Local FastEmbed Reranker Service

Standalone Python + FastAPI CPU cross-encoder reranking sidecar using [`jinaai/jina-reranker-v1-turbo-en`](https://huggingface.co/jinaai/jina-reranker-v1-turbo-en) via **FastEmbed** (`TextCrossEncoder`, ONNX Runtime).

This service runs inside `backend/local-reranker/` as an independent HTTP sidecar on `http://127.0.0.1:8001`, separate from the Node.js backend process and dependencies.

> **Score Normalization:**  
> `jinaai/jina-reranker-v1-turbo-en` produces raw cross-encoder logits. [`LocalFastEmbedReranker`](app/reranker.py) sorts descending by `raw_score` and applies strictly monotonic sigmoid scaling (`0` to `100`, rounded to 4 decimals) via `normalize_logit_to_score()` without altering ranking order.

---

## 1. Python Environment Setup (Windows)

Verify Python `3.11+` (verified on Python `3.14.7`) is installed:

```powershell
py --version
```

Create and activate an isolated virtual environment inside `backend\local-reranker\`:

```powershell
cd D:\AI-Document-pipeline\backend\local-reranker
py -m venv venv
.\venv\Scripts\Activate.ps1
```

---

## 2. Dependency Installation

Upgrade `pip` and install required packages:

```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Installed runtime packages (`requirements.txt`):
- `fastembed>=0.9.0`
- `fastapi>=0.115.0`
- `uvicorn>=0.32.0`
- `pydantic>=2.10.0`

---

## 3. Model Cache Location

By default, [`app/config.py`](app/config.py) stores downloaded ONNX model files inside the local project directory (and avoids using `C:\` disk space):

```text
backend/local-reranker/.cache/fastembed
```

You can override the cache path with `FASTEMBED_CACHE_PATH` if needed. Both `venv/` and `.cache/` are ignored by `.gitignore`.

---

## 4. Environment Configuration

| Variable | Default | Description |
| --- | --- | --- |
| `RERANKER_MODEL_NAME` | `jinaai/jina-reranker-v1-turbo-en` | FastEmbed ONNX cross-encoder model ID |
| `FASTEMBED_CACHE_PATH` | `backend/local-reranker/.cache/fastembed` | Local cache directory for ONNX model weights |
| `RERANKER_HOST` | `127.0.0.1` | FastAPI bind host |
| `RERANKER_PORT` | `8001` | FastAPI listen port |
| `RERANKER_BATCH_SIZE` | `16` | Cross-encoder inference batch size |
| `RERANKER_THREADS` | *(unset / auto)* | Optional ONNX thread count |

---

## 5. Starting the FastAPI Sidecar

The model loads once at startup using FastAPI `lifespan` (`cuda=False` for CPU execution) and is reused across requests under a serialized `asyncio.Lock`:

```powershell
cd D:\AI-Document-pipeline\backend\local-reranker
.\venv\Scripts\uvicorn.exe app.main:app --host 127.0.0.1 --port 8001
```

Keep this process running alongside the Node.js backend (`RERANK_PROVIDER=fastembed`, `LOCAL_RERANKER_URL=http://127.0.0.1:8001`). If the sidecar is unavailable or times out, the Node.js backend automatically falls back to `fallbackRerankChunks()`.

---

## 6. Running the Verification Script

In a second terminal while the server is running:

```powershell
cd D:\AI-Document-pipeline\backend\local-reranker
.\venv\Scripts\python.exe scripts\test_reranker.py
```

---

## 7. Endpoints

- `GET /` — basic service & model status
- `GET /health` — returns `200` when `model_loaded` is `true`, `503` otherwise
- `POST /rerank` — accepts `{ "query": string, "documents": [{ "id": string, "content": string }], "topK"?: number }` and returns sorted `{ "success": true, "model": string, "results": [{ "id", "content", "score", "raw_score", "rank" }], "duration_ms": number }`
