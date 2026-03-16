"""
main.py — Brain: unified ingestion + RAG + auth server.

Endpoints:
  GET  /                    — health
  GET  /health              — health + Qdrant stats
  GET  /stats               — collection stats
  POST /query               — RAG query (JWT optional; token → RBAC)

  POST /ingest/text         — ingest raw text (n8n compatible)
  POST /ingest/file         — ingest uploaded file
  POST /ingest/{source}     — trigger DataBridge connector (gmail/filesystem/google_sheets/discord)
  POST /ingest/all          — trigger all enabled connectors

  GET  /status              — all connector statuses
  GET  /status/{source}     — single connector status
  GET  /config              — connector config
  PATCH /config             — update connector config
  GET  /logs                — real-time log stream (polling)

  GET  /quality/stats       — knowledge base quality analysis
  GET  /quality/coverage    — collection coverage by tag

  /auth/*                   — login, users, collections (JWT)
"""
from __future__ import annotations

import asyncio
import os
import time
from collections import defaultdict
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Dict, Optional

import structlog
import uvicorn
from fastapi import (
    BackgroundTasks, Depends, FastAPI, File, HTTPException,
    Query, UploadFile
)
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from pydantic import BaseModel

from config.settings import settings
from core.log_buffer import push as _log_push
from core.qdrant_store import qdrant
from core import runtime_config as _rc
from scheduler import create_scheduler, last_results, run_connector
from auth.router import router as auth_router
from auth.database import init_db
from query.engine import query as _rag_query, get_collection_stats
from ingestion.file_readers import read_file

# ── Logging setup ─────────────────────────────────────────────────────────────

def _buffer_processor(_logger, method, event_dict):
    record = dict(event_dict)
    record["_t"] = time.time()
    record["_level"] = method
    _log_push(record)
    return event_dict

structlog.configure(
    processors=[
        structlog.processors.TimeStamper(fmt="iso"),
        _buffer_processor,
        structlog.dev.ConsoleRenderer(),
    ]
)
log = structlog.get_logger()

# ── App ───────────────────────────────────────────────────────────────────────

app = FastAPI(
    title="Brain",
    description="Unified ingestion + RAG + auth service",
    version="2.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(auth_router)

@app.get("/ui", include_in_schema=False)
def serve_ui():
    return FileResponse(Path(__file__).parent / "ui.html")

security_optional = HTTPBearer(auto_error=False)

# ── Connectors map ────────────────────────────────────────────────────────────

from connectors.discord import DiscordConnector
from connectors.filesystem import FilesystemConnector
from connectors.gmail import GmailConnector
from connectors.google_sheets import GoogleSheetsConnector

CONNECTORS = {
    "google_sheets": GoogleSheetsConnector,
    "gmail":         GmailConnector,
    "filesystem":    FilesystemConnector,
    "discord":       DiscordConnector,
}

ENABLE_KEYS: Dict[str, str] = {
    "google_sheets": "enable_google_sheets",
    "gmail":         "enable_gmail",
    "filesystem":    "enable_filesystem",
    "discord":       "enable_discord",
}

SCHEDULE_KEYS: Dict[str, str] = {
    "google_sheets": "schedule_sheets",
    "gmail":         "schedule_gmail",
    "filesystem":    "schedule_filesystem",
    "discord":       "schedule_discord",
}

GMAIL_FILTER_KEYS  = {"gmail_days_back", "gmail_label_filter", "gmail_filter_to", "gmail_filter_from", "gmail_filter_subject"}
SHEETS_KEYS        = {"sheets_ids"}
FILESYSTEM_KEYS    = {"fs_watch_dirs", "fs_extensions"}
DISCORD_KEYS       = {"discord_guild_ids", "discord_channel_ids", "discord_days_back"}
ALLOWED_CONFIG_KEYS = (
    set(ENABLE_KEYS.values()) | set(SCHEDULE_KEYS.values())
    | GMAIL_FILTER_KEYS | SHEETS_KEYS | FILESYSTEM_KEYS | DISCORD_KEYS
)

scheduler = None


# ── Lifecycle ─────────────────────────────────────────────────────────────────

@app.on_event("startup")
async def startup():
    global scheduler
    # Init PostgreSQL
    init_db()
    log.info("PostgreSQL DB initialized")

    # Ensure Qdrant collection
    try:
        qdrant.ensure_collection()
    except Exception as e:
        log.error("Qdrant connection failed", error=str(e))

    # Start APScheduler
    scheduler = create_scheduler()
    scheduler.start()
    log.info("Scheduler started")

    # Start filesystem watcher
    from connectors.filesystem import watch_filesystem
    asyncio.create_task(watch_filesystem())

    # Ollama connectivity check
    if settings.llm_provider == "ollama" or settings.embedding_provider == "ollama":
        try:
            import requests as _req
            r = _req.get(f"{settings.ollama_base_url}/api/tags", timeout=3)
            models = [m["name"] for m in r.json().get("models", [])]
            log.info("Ollama connected", url=settings.ollama_base_url, models=models)
        except Exception as e:
            log.warning("Ollama not reachable", url=settings.ollama_base_url, error=str(e))

    if settings.ingest_on_startup:
        from scheduler import run_all_now
        asyncio.create_task(run_all_now())
        log.info("Initial ingestion started (INGEST_ON_STARTUP=true)")


@app.on_event("shutdown")
async def shutdown():
    if scheduler:
        scheduler.shutdown()
    log.info("Brain shut down")


# ── Health ────────────────────────────────────────────────────────────────────

@app.get("/", tags=["Health"])
async def root():
    return {"service": "Brain", "version": "2.0.0", "docs": "/docs"}


@app.get("/health", tags=["Health"])
async def health():
    stats = get_collection_stats()
    return {"status": "healthy", **stats}


@app.get("/stats", tags=["Health"])
async def stats():
    return get_collection_stats()


# ── RAG Query ─────────────────────────────────────────────────────────────────

class QueryRequest(BaseModel):
    question: str
    top_k: Optional[int] = 25


class QueryResponse(BaseModel):
    answer: str
    sources: list[str]
    chunks_used: int
    model: str


@app.post("/query", response_model=QueryResponse, tags=["Query"])
def query_kb(
    req: QueryRequest,
    credentials: HTTPAuthorizationCredentials = Depends(security_optional),
):
    """
    RAG query. With JWT token → RBAC (only allowed collections searched).
    Without token (n8n/bot) → full access.
    """
    if not req.question.strip():
        raise HTTPException(status_code=400, detail="Empty question.")

    allowed_collections = None
    if credentials:
        try:
            from auth.jwt_handler import decode_token
            from auth.database import get_user_collections, SessionLocal
            payload = decode_token(credentials.credentials)
            user_id = payload.get("sub")
            if user_id:
                db = SessionLocal()
                try:
                    allowed_collections = get_user_collections(db, user_id)
                finally:
                    db.close()
        except Exception:
            pass  # invalid token → open access

    result = _rag_query(req.question, top_k=req.top_k, allowed_collections=allowed_collections)
    return QueryResponse(
        answer=result.answer,
        sources=result.sources,
        chunks_used=result.chunks_used,
        model=result.model,
    )


# ── Ingest: raw text (n8n compatible) ─────────────────────────────────────────

class IngestTextRequest(BaseModel):
    text: str
    source: str
    source_tag: Optional[str] = "manual"
    file_type: Optional[str] = "text"
    priority: Optional[int] = 1


@app.post("/ingest/text", tags=["Ingestion"])
def ingest_text(req: IngestTextRequest):
    """Ingest raw text directly — used by n8n workflows."""
    from core.chunker import chunk_text
    chunks = [c.text for c in chunk_text(req.text)]
    if not chunks:
        return {"status": "ok", "chunks_stored": 0}
    n = qdrant.upsert_chunks(
        source=req.source_tag or req.source,
        source_id=req.source,
        doc_id=req.source,
        title=req.source,
        chunks=chunks,
        metadata={
            "source_tag": req.source_tag,
            "file_type":  req.file_type,
            "priority":   req.priority,
            "indexed_at": datetime.now().isoformat(),
        },
    )
    return {"status": "ok", "chunks_stored": n, "source": req.source}


# ── Ingest: file upload ───────────────────────────────────────────────────────

@app.post("/ingest/file", tags=["Ingestion"])
async def ingest_file(file: UploadFile = File(...)):
    """Upload and ingest a file."""
    tmp_path = Path(f"/tmp/{file.filename}")
    tmp_path.write_bytes(await file.read())
    text = read_file(tmp_path)
    tmp_path.unlink(missing_ok=True)

    if not text:
        raise HTTPException(status_code=422, detail=f"Unsupported file format: {file.filename}")

    from core.chunker import chunk_text
    chunks = [c.text for c in chunk_text(text)]
    suffix = Path(file.filename).suffix.lower().lstrip(".")
    n = qdrant.upsert_chunks(
        source="upload",
        source_id=file.filename,
        doc_id=file.filename,
        title=file.filename,
        chunks=chunks,
        metadata={"file_type": suffix, "indexed_at": datetime.now().isoformat()},
    )
    return {"status": "ok", "chunks_stored": n, "filename": file.filename}


# ── Ingest: DataBridge connectors ─────────────────────────────────────────────

def _effective(key: str) -> Any:
    return _rc.effective(key)


async def _run_enabled_now():
    enabled = [src for src, k in ENABLE_KEYS.items() if _effective(k)]
    log.info("Running all enabled connectors", sources=enabled)
    tasks = [run_connector(name, cls) for name, cls in CONNECTORS.items() if name in enabled]
    await asyncio.gather(*tasks, return_exceptions=True)


@app.post("/ingest/all", tags=["Ingestion"])
async def ingest_all(background_tasks: BackgroundTasks):
    """Trigger all enabled connectors."""
    background_tasks.add_task(_run_enabled_now)
    return {"status": "triggered", "message": "All enabled connectors started"}


@app.post("/ingest/{source}", tags=["Ingestion"])
async def ingest_source(source: str, background_tasks: BackgroundTasks):
    """Trigger a specific connector by name."""
    if source not in CONNECTORS:
        raise HTTPException(status_code=404, detail=f"Unknown source '{source}'. Valid: {list(CONNECTORS.keys())}")
    background_tasks.add_task(run_connector, source, CONNECTORS[source])
    return {"status": "triggered", "source": source}


# ── Connector status ──────────────────────────────────────────────────────────

@app.get("/status", tags=["Status"])
async def get_status():
    try:
        qdrant_info = qdrant.collection_info()
        qdrant_info["collection"] = settings.qdrant_collection
    except Exception as e:
        qdrant_info = {"error": str(e)}

    connector_status = {}
    for name, cls in CONNECTORS.items():
        c = cls()
        result = last_results.get(name)
        connector_status[name] = {
            "enabled":    _effective(ENABLE_KEYS[name]),
            "configured": c.is_configured(),
            "schedule":   _effective(SCHEDULE_KEYS[name]),
            "last_result": result,
            "last_run":   result.get("last_run") if result else None,
        }

    return {
        "timestamp":  datetime.utcnow().isoformat(),
        "qdrant":     qdrant_info,
        "connectors": connector_status,
    }


@app.get("/status/{source}", tags=["Status"])
async def get_source_status(source: str):
    if source not in CONNECTORS:
        raise HTTPException(status_code=404, detail=f"Unknown source: {source}")
    c = CONNECTORS[source]()
    result = last_results.get(source)
    return {
        "source":     source,
        "enabled":    _effective(ENABLE_KEYS[source]),
        "configured": c.is_configured(),
        "schedule":   _effective(SCHEDULE_KEYS[source]),
        "last_result": result,
        "last_run":   result.get("last_run") if result else None,
    }


# ── Config ────────────────────────────────────────────────────────────────────

def _serialize_env_val(val: Any) -> Optional[str]:
    if val is None:
        return None
    if isinstance(val, bool):
        return str(val).lower()
    return str(val)


def _update_dotenv(updates: Dict[str, Any]) -> None:
    env_path = Path(".env")
    lines = env_path.read_text(encoding="utf-8").splitlines(keepends=True) if env_path.exists() else []
    updated: set = set()
    new_lines = []
    for line in lines:
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or "=" not in stripped:
            new_lines.append(line)
            continue
        file_key = stripped.split("=", 1)[0].strip().upper()
        match = next((k for k in updates if k.upper() == file_key), None)
        if match:
            updated.add(match)
            serialized = _serialize_env_val(updates[match])
            if serialized is not None:
                new_lines.append(f"{file_key}={serialized}\n")
        else:
            new_lines.append(line)
    for key, val in updates.items():
        if key not in updated:
            serialized = _serialize_env_val(val)
            if serialized is not None:
                new_lines.append(f"{key.upper()}={serialized}\n")
    env_path.write_text("".join(new_lines), encoding="utf-8")


@app.get("/config", tags=["Config"])
async def get_config():
    return {
        "enable_google_sheets": _effective("enable_google_sheets"),
        "enable_gmail":         _effective("enable_gmail"),
        "enable_filesystem":    _effective("enable_filesystem"),
        "enable_discord":       _effective("enable_discord"),
        "schedule_sheets":      _effective("schedule_sheets"),
        "schedule_gmail":       _effective("schedule_gmail"),
        "schedule_filesystem":  _effective("schedule_filesystem"),
        "schedule_discord":     _effective("schedule_discord"),
        "sheets_ids":           _effective("sheets_ids"),
        "gmail_days_back":      _effective("gmail_days_back"),
        "gmail_label_filter":   _effective("gmail_label_filter"),
        "gmail_filter_to":      _effective("gmail_filter_to"),
        "gmail_filter_from":    _effective("gmail_filter_from"),
        "gmail_filter_subject": _effective("gmail_filter_subject"),
        "fs_watch_dirs":        _effective("fs_watch_dirs"),
        "fs_extensions":        _effective("fs_extensions"),
        "discord_guild_ids":    _effective("discord_guild_ids"),
        "discord_channel_ids":  _effective("discord_channel_ids"),
        "discord_days_back":    _effective("discord_days_back"),
        "chunk_size":           settings.chunk_size,
        "chunk_overlap":        settings.chunk_overlap,
        "embedding_provider":   settings.embedding_provider,
        "embedding_model":      settings.embedding_model,
        "qdrant_collection":    settings.qdrant_collection,
        "llm_provider":         settings.llm_provider,
        "ollama_base_url":      settings.ollama_base_url,
        "ollama_llm_model":     settings.ollama_llm_model,
        "ollama_embedding_model": settings.ollama_embedding_model,
    }


class ConfigUpdateRequest(BaseModel):
    updates: Dict[str, Any]


@app.patch("/config", tags=["Config"])
async def update_config(body: ConfigUpdateRequest):
    invalid = set(body.updates.keys()) - ALLOWED_CONFIG_KEYS
    if invalid:
        raise HTTPException(status_code=400, detail=f"Not allowed: {sorted(invalid)}")
    for key, value in body.updates.items():
        _rc.set_override(key, value)
        log.info("Config updated", key=key, value=value)
    try:
        _update_dotenv(body.updates)
    except Exception as e:
        log.warning("Could not write .env", error=str(e))
    return {"status": "ok", "updated": list(body.updates.keys())}


# ── Filesystem cache ──────────────────────────────────────────────────────────

@app.get("/ollama/status", tags=["Health"])
def ollama_status():
    """Check Ollama connectivity and list loaded models."""
    try:
        import requests as _req
        r = _req.get(f"{settings.ollama_base_url}/api/tags", timeout=3)
        models = [m["name"] for m in r.json().get("models", [])]
        return {"reachable": True, "url": settings.ollama_base_url, "models": models}
    except Exception as e:
        return {"reachable": False, "url": settings.ollama_base_url, "error": str(e)}


@app.delete("/connectors/filesystem/cache", tags=["Connectors"])
def clear_filesystem_cache():
    """Delete the mtime cache so all files are re-processed on next ingestion."""
    import os
    from connectors.filesystem import MTIME_CACHE_FILE
    if os.path.exists(MTIME_CACHE_FILE):
        os.remove(MTIME_CACHE_FILE)
        log.info("Filesystem mtime cache cleared")
        return {"status": "ok", "message": "Cache cleared — next ingestion will re-process all files"}
    return {"status": "ok", "message": "Cache was already empty"}


# ── Log stream ────────────────────────────────────────────────────────────────

_LOG_SKIP = {"timestamp", "_t", "_level"}


@app.get("/logs", tags=["Logs"])
async def get_logs(since: float = Query(default=0.0)):
    from core.log_buffer import since as buf_since, recent
    items = buf_since(since) if since else recent(150)

    def _fmt(r: Dict[str, Any]) -> Dict[str, Any]:
        return {k: v for k, v in r.items() if k not in _LOG_SKIP}

    return {"logs": [_fmt(r) for r in items], "cursor": time.time()}


# ── Quality checks ────────────────────────────────────────────────────────────

@app.get("/quality/stats", tags=["Quality"])
def quality_stats():
    from qdrant_client import QdrantClient
    client = QdrantClient(url=settings.qdrant_url)
    collection = settings.qdrant_collection

    all_points = []
    offset = None
    while True:
        result, offset = client.scroll(
            collection_name=collection, limit=1000, offset=offset,
            with_payload=True, with_vectors=False,
        )
        all_points.extend(result)
        if offset is None:
            break

    tag_counts = defaultdict(int)
    source_dates = {}
    source_chunks = defaultdict(int)

    for point in all_points:
        payload = point.payload or {}
        tag = payload.get("source_tag") or payload.get("source", "unknown")
        tag_counts[tag] += 1
        src = payload.get("source", "")
        indexed_at = payload.get("indexed_at", "") or payload.get("timestamp", "")
        source_chunks[src] += 1
        if src and indexed_at:
            if src not in source_dates or indexed_at < source_dates[src]:
                source_dates[src] = indexed_at

    cutoff = (datetime.now() - timedelta(days=180)).isoformat()
    outdated = [
        {"source": s, "indexed_at": d, "chunks": source_chunks[s]}
        for s, d in source_dates.items() if d < cutoff
    ]
    outdated.sort(key=lambda x: x["indexed_at"])

    source_names = list(source_chunks.keys())
    duplicate_suspects = []
    seen: set = set()
    for i, s1 in enumerate(source_names):
        if s1 in seen:
            continue
        name1 = s1.lower().replace("\\", "/").split("/")[-1]
        for s2 in source_names[i + 1:]:
            name2 = s2.lower().replace("\\", "/").split("/")[-1]
            if name1 == name2 and s1 != s2:
                duplicate_suspects.append({"source1": s1, "source2": s2, "filename": name1})
                seen.add(s1)
                seen.add(s2)

    total = len(all_points)
    issues = len(outdated) + len(duplicate_suspects)
    health = max(0, 100 - (issues / max(total, 1) * 1000))

    return {
        "generated_at":       datetime.now().isoformat(),
        "total_vectors":      total,
        "total_sources":      len(source_chunks),
        "tag_breakdown":      dict(tag_counts),
        "outdated_docs":      outdated[:20],
        "duplicate_suspects": duplicate_suspects[:20],
        "oldest_docs":        sorted(
            [{"source": s, "indexed_at": d} for s, d in source_dates.items()],
            key=lambda x: x["indexed_at"]
        )[:10],
        "issues_count":       issues,
        "health_score":       round(health, 1),
    }


@app.get("/quality/coverage", tags=["Quality"])
def quality_coverage():
    from qdrant_client import QdrantClient
    client = QdrantClient(url=settings.qdrant_url)
    collection = settings.qdrant_collection

    expected_tags = ["telenor", "yettel", "mvmi", "egis", "extended_ecm",
                     "oscript", "telenor_dk", "gmail", "filesystem",
                     "google_sheets", "discord"]
    tag_counts: Dict[str, int] = defaultdict(int)

    offset = None
    while True:
        result, offset = client.scroll(
            collection_name=collection, limit=1000, offset=offset,
            with_payload=True, with_vectors=False,
        )
        for point in result:
            payload = point.payload or {}
            tag = payload.get("source_tag") or payload.get("source", "unknown")
            tag_counts[tag] += 1
        if offset is None:
            break

    coverage = {}
    missing = []
    for tag in expected_tags:
        count = tag_counts.get(tag, 0)
        coverage[tag] = count
        if count == 0:
            missing.append(tag)

    return {
        "coverage":           coverage,
        "missing_collections": missing,
        "extra_collections":  [t for t in tag_counts if t not in expected_tags],
        "total_vectors":      sum(tag_counts.values()),
    }


# ── Entrypoint ────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    uvicorn.run(
        "main:app",
        host=settings.api_host,
        port=settings.api_port,
        reload=False,
        log_level=settings.log_level.lower(),
    )
