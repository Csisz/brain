"""
query/engine.py
RAG lekérdező motor — Qdrant keresés + Claude válasz.
"""
import os
from dataclasses import dataclass

import anthropic
from openai import OpenAI
from qdrant_client import QdrantClient

from config.settings import settings

EMBEDDING_MODEL = settings.embedding_model
COLLECTION      = settings.qdrant_collection
CLAUDE_MODEL    = settings.claude_model
TOP_K            = 6    # hány chunk-ot adjunk a Claude-nak kontextusként
PRIORITY_BOOST   = 0.25 # prioritás szintenként ennyi bónuszt kap a cosine score-hoz

SYSTEM_PROMPT = """Te egy személyes AI asszisztens vagy, aki az informatikai tanácsadó 
saját dokumentumain, e-mailjein és munkafájljain alapuló tudásbázisból válaszol.

Szabályok:
- Csak a megadott kontextusban lévő információkra alapozz.
- Ha a kontextus nem tartalmaz elég információt, mondd meg egyértelműen.
- Mindig jelöld meg, melyik forrásból (e-mail tárgy, fájlnév) származik az info.
- Válaszolj magyarán, tömören és pontosan.
- Ha több releváns forrás van, összegezd őket."""


@dataclass
class QueryResult:
    answer: str
    sources: list[str]
    chunks_used: int
    model: str


def query(question: str, top_k: int = TOP_K, allowed_collections: list[str] | None = None) -> QueryResult:
    """
    Kérdésre válaszol a tudásbázis alapján.
    allowed_collections: ha meg van adva, csak ezekből a source_tag-ekből keres.
    None esetén minden kollekció elérhető (n8n / bot hívások).
    """
    from qdrant_client.models import Filter, FieldCondition, MatchAny

    oai    = OpenAI(api_key=settings.openai_api_key)
    qdrant = QdrantClient(url=settings.qdrant_url)
    claude = anthropic.Anthropic(api_key=settings.anthropic_api_key)

    # 1. Kérdés vektorizálása
    q_vec = oai.embeddings.create(
        model=EMBEDDING_MODEL, input=question
    ).data[0].embedding

    # 2. Kollekció szűrő összerakása
    query_filter = None
    if allowed_collections is not None:
        if len(allowed_collections) == 0:
            return QueryResult(
                answer="Nincs hozzáférése egyetlen kollekcióhoz sem.",
                sources=[],
                chunks_used=0,
                model=CLAUDE_MODEL,
            )
        # Match on source_tag (second_brain pipeline) OR source (DataBridge pipeline)
        query_filter = Filter(
            should=[
                FieldCondition(key="source_tag", match=MatchAny(any=allowed_collections)),
                FieldCondition(key="source",     match=MatchAny(any=allowed_collections)),
            ]
        )

    # 3. Keresés a vektoros adatbázisban (3x több találat a re-rankinghoz)
    hits = qdrant.query_points(
        collection_name=COLLECTION,
        query=q_vec,
        limit=top_k * 3,
        with_payload=True,
        query_filter=query_filter,
    ).points

    if not hits:
        return QueryResult(
            answer="A tudásbázis még üres, vagy nem találtam releváns dokumentumot.",
            sources=[],
            chunks_used=0,
            model=CLAUDE_MODEL,
        )

    # 3b. Priority-alapú re-ranking
    def _boosted_score(hit) -> float:
        p = hit.payload.get("priority", 1)
        return hit.score * (1 + (p - 1) * PRIORITY_BOOST)

    hits = sorted(hits, key=_boosted_score, reverse=True)[:top_k]

    # 4. Kontextus összerakása forrás-annotációkkal
    context_parts = []
    sources       = []
    for i, hit in enumerate(hits, 1):
        src   = hit.payload.get("source", "ismeretlen forrás")
        date  = hit.payload.get("date", hit.payload.get("indexed_at", ""))[:10]
        ftype = hit.payload.get("file_type", "")
        label = f"{src}" + (f" [{date}]" if date else "")
        context_parts.append(f"[{i}] {label}\n{hit.payload['text']}")
        if label not in sources:
            sources.append(label)

    context = "\n\n---\n\n".join(context_parts)

    # 4. Claude API hívás
    response = claude.messages.create(
        model=CLAUDE_MODEL,
        max_tokens=1500,
        system=SYSTEM_PROMPT,
        messages=[{
            "role": "user",
            "content": f"Kontextus (releváns dokumentumrészletek):\n\n{context}\n\n"
                       f"Kérdés: {question}",
        }],
    )

    return QueryResult(
        answer=response.content[0].text,
        sources=sources,
        chunks_used=len(hits),
        model=CLAUDE_MODEL,
    )


def get_collection_stats() -> dict:
    """Visszaadja a kollekció aktuális állapotát."""
    qdrant = QdrantClient(url=settings.qdrant_url)
    try:
        info = qdrant.get_collection(COLLECTION)
        # vectors_count vagy points_count — verziófüggő
        count = getattr(info, "vectors_count", None) \
             or getattr(info, "points_count", None) \
             or info.config.params.vectors.size
        return {
            "collection":    COLLECTION,
            "total_vectors": count,
            "status":        str(info.status),
        }
    except Exception as e:
        # Próbáljuk meg a collection_info-val
        try:
            result = qdrant.count(collection_name=COLLECTION)
            return {
                "collection":    COLLECTION,
                "total_vectors": result.count,
                "status":        "green",
            }
        except Exception:
            return {"collection": COLLECTION, "total_vectors": 0, "status": "not_found"}