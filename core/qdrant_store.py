"""
Qdrant wrapper — handles collection creation, upsert, dedup, and search.

Each point stored in Qdrant has this payload structure:
{
    "source":       "google_sheets" | "gmail" | "filesystem" | "discord",
    "source_id":    str,   # unique ID within source (sheet row, email id, file path, message id)
    "doc_id":       str,   # parent document ID (spreadsheet id, thread id, file path, channel+date)
    "title":        str,   # human-readable document title
    "text":         str,   # the chunk text
    "chunk_index":  int,
    "chunk_total":  int,
    "url":          str | None,
    "author":       str | None,
    "timestamp":    str | None,   # ISO 8601
    "metadata":     dict,         # source-specific extra fields
}
"""
import hashlib
import uuid
from typing import Any, Dict, List, Optional

import structlog
from qdrant_client import QdrantClient as _QdrantClient
from qdrant_client.http import models
from qdrant_client.http.exceptions import UnexpectedResponse

from config.settings import settings
from core.embedder import embedder

log = structlog.get_logger()


def _make_point_id(source: str, source_id: str, chunk_index: int) -> str:
    """Deterministic UUID from source + id + chunk so re-ingestion is idempotent."""
    raw = f"{source}::{source_id}::{chunk_index}"
    return str(uuid.UUID(hashlib.md5(raw.encode()).hexdigest()))


class QdrantStore:
    def __init__(self):
        self._client: Optional[_QdrantClient] = None

    def _get_client(self) -> _QdrantClient:
        if self._client is None:
            kwargs: Dict[str, Any] = {"url": settings.qdrant_url}
            if settings.qdrant_api_key:
                kwargs["api_key"] = settings.qdrant_api_key
            self._client = _QdrantClient(**kwargs)
            log.info("Qdrant client connected", url=settings.qdrant_url)
        return self._client

    def ensure_collection(self):
        """Create collection if it doesn't exist yet, and ensure all indexes exist."""
        client = self._get_client()
        col = settings.qdrant_collection
        collection_existed = True
        try:
            client.get_collection(col)
            log.info("Qdrant collection exists", collection=col)
        except (UnexpectedResponse, Exception):
            collection_existed = False
            log.info("Creating Qdrant collection", collection=col, dim=embedder.dim)
            client.create_collection(
                collection_name=col,
                vectors_config=models.VectorParams(
                    size=embedder.dim,
                    distance=models.Distance.COSINE,
                ),
            )

        # Ensure keyword indexes (idempotent — Qdrant ignores duplicate index creation)
        for field in ["source", "doc_id", "timestamp"]:
            try:
                client.create_payload_index(
                    collection_name=col,
                    field_name=field,
                    field_schema=models.PayloadSchemaType.KEYWORD,
                )
            except Exception:
                pass

        # Ensure full-text index on 'text' field (required for MatchText keyword search)
        try:
            client.create_payload_index(
                collection_name=col,
                field_name="text",
                field_schema=models.TextIndexParams(
                    type=models.TextIndexType.TEXT,
                    tokenizer=models.TokenizerType.WORD,
                    min_token_len=3,
                    max_token_len=30,
                    lowercase=True,
                ),
            )
            log.info("Full-text index ensured on 'text' field", collection=col)
        except Exception as e:
            log.warning("Could not create full-text index on 'text'", error=str(e))

        if not collection_existed:
            log.info("Collection created with indexes")

    def upsert_chunks(
        self,
        source: str,
        source_id: str,
        doc_id: str,
        title: str,
        chunks: List[str],
        url: Optional[str] = None,
        author: Optional[str] = None,
        timestamp: Optional[str] = None,
        metadata: Optional[Dict] = None,
    ) -> int:
        """
        Embed and upsert chunks into Qdrant.
        Returns number of points upserted.
        """
        if not chunks:
            return 0

        client = self._get_client()
        col = settings.qdrant_collection
        metadata = metadata or {}
        total = len(chunks)

        log.info("Embedding chunks", source=source, doc_id=doc_id, count=total)
        vectors = embedder.embed(chunks)

        points = []
        for i, (text, vector) in enumerate(zip(chunks, vectors)):
            point_id = _make_point_id(source, source_id, i)
            payload = {
                "source": source,
                "source_id": source_id,
                "doc_id": doc_id,
                "title": title,
                "text": text,
                "chunk_index": i,
                "chunk_total": total,
                "url": url,
                "author": author,
                "timestamp": timestamp,
                "metadata": metadata,
            }
            points.append(models.PointStruct(id=point_id, vector=vector, payload=payload))

        # Upsert in batches of 100
        batch_size = 100
        for i in range(0, len(points), batch_size):
            client.upsert(collection_name=col, points=points[i:i + batch_size])

        log.info("Upserted chunks", source=source, doc_id=doc_id, count=total)
        return total

    def delete_by_doc_id(self, source: str, doc_id: str):
        """Remove all chunks for a document (used before re-ingesting updated docs)."""
        client = self._get_client()
        client.delete(
            collection_name=settings.qdrant_collection,
            points_selector=models.FilterSelector(
                filter=models.Filter(
                    must=[
                        models.FieldCondition(key="source", match=models.MatchValue(value=source)),
                        models.FieldCondition(key="doc_id", match=models.MatchValue(value=doc_id)),
                    ]
                )
            ),
        )
        log.info("Deleted doc chunks", source=source, doc_id=doc_id)

    def search(self, query: str, source_filter: Optional[str] = None, top_k: int = 5) -> List[Dict]:
        """Semantic search — used by the optional test chat endpoint."""
        client = self._get_client()
        vec = embedder.embed_one(query)
        filt = None
        if source_filter:
            filt = models.Filter(
                must=[models.FieldCondition(key="source", match=models.MatchValue(value=source_filter))]
            )
        results = client.search(
            collection_name=settings.qdrant_collection,
            query_vector=vec,
            query_filter=filt,
            limit=top_k,
            with_payload=True,
        )
        return [
            {"score": r.score, "text": r.payload.get("text"), "source": r.payload.get("source"),
             "title": r.payload.get("title"), "url": r.payload.get("url")}
            for r in results
        ]

    def collection_info(self) -> Dict:
        client = self._get_client()
        info = client.get_collection(settings.qdrant_collection)
        return {
            "points_count": info.points_count,
            "vectors_count": info.vectors_count,
            "status": str(info.status),
        }


# Singleton
qdrant = QdrantStore()
