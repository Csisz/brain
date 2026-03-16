"""
query/engine.py
RAG lekérdező motor — Qdrant keresés + LLM válasz (Anthropic vagy Ollama).
"""
import re
from dataclasses import dataclass

from qdrant_client import QdrantClient

from config.settings import settings

COLLECTION     = settings.qdrant_collection
TOP_K          = 25    # hány chunk-ot adjunk az LLM-nek kontextusként (Anthropic)
TOP_K_OLLAMA   = 6     # kisebb kontextus helyi modellhez (overridable: OLLAMA_TOP_K)
PRIORITY_BOOST = 0.25  # per-chunk priority boost (payload "priority" field)

# Source-type boost — additive score bump per source connector
# Values are read from settings so they can be tuned in .env
def _source_boost(source: str) -> float:
    return {
        "google_sheets": settings.source_priority_sheets,
        "gmail":         settings.source_priority_gmail,
        "filesystem":    settings.source_priority_filesystem,
        "discord":       settings.source_priority_discord,
    }.get(source, 0.0)

# Active model label for display/logging
def _active_model() -> str:
    if settings.llm_provider == "ollama":
        return settings.ollama_llm_model
    return settings.claude_model

SYSTEM_PROMPT = """Te egy személyes AI asszisztens vagy, aki az informatikai tanácsadó
saját dokumentumain, e-mailjein és munkafájljain alapuló tudásbázisból válaszol.

Szabályok:
- Csak a megadott kontextusban lévő információkra alapozz.
- Ha a kontextus nem tartalmaz elég információt, mondd meg egyértelműen.
- Mindig jelöld meg, melyik forrásból (e-mail tárgy, fájlnév) származik az info.
- Válaszolj magyarán, tömören és pontosan.
- Ha több releváns forrás van, összegezd őket.

Forrás prioritás (megbízhatóság sorrendben):
1. google_sheets — elsődleges, hiteles rendszerleírás; ha más forrással ellentmond, ez az irányadó.
2. gmail — kommunikációs kontextus, kiegészítő információ.
3. filesystem — támogató dokumentumok.
4. discord — informális csatorna, legalacsonyabb megbízhatóság.

Ha ugyanarról a témáról több forrás is tartalmaz adatot, a google_sheets adatait tekintsd mérvadónak."""


@dataclass
class QueryResult:
    answer: str
    sources: list[str]
    chunks_used: int
    model: str


_HOSTNAME_RE = re.compile(r'\b\w[\w-]*(?:\.\w[\w-]*){3,}\b')


def _embed_query(question: str) -> list[float]:
    """Embed the query using the configured provider."""
    if settings.embedding_provider == "ollama":
        import requests
        r = requests.post(
            f"{settings.ollama_base_url}/api/embeddings",
            json={"model": settings.ollama_embedding_model, "prompt": question, "keep_alive": -1},
            timeout=120,
        )
        r.raise_for_status()
        return r.json()["embedding"]
    else:
        from openai import OpenAI
        oai = OpenAI(api_key=settings.openai_api_key)
        return oai.embeddings.create(
            model=settings.embedding_model, input=question
        ).data[0].embedding


def _ask_llm(system: str, user: str) -> str:
    """Send a prompt to the configured LLM and return the text response."""
    if settings.llm_provider == "ollama":
        import requests
        r = requests.post(
            f"{settings.ollama_base_url}/api/chat",
            json={
                "model": settings.ollama_llm_model,
                "stream": False,
                "keep_alive": -1,
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user",   "content": user},
                ],
            },
            timeout=300,
        )
        r.raise_for_status()
        return r.json()["message"]["content"]
    else:
        import anthropic as _anthropic
        client = _anthropic.Anthropic(api_key=settings.anthropic_api_key)
        msg = client.messages.create(
            model=settings.claude_model,
            max_tokens=1500,
            system=system,
            messages=[{"role": "user", "content": user}],
        )
        return msg.content[0].text


def _extract_hostnames(text: str) -> list[str]:
    """Return any FQDN-like tokens found in the query (e.g. hunedmsproddb03.hun.ad.egisplc.com)."""
    return _HOSTNAME_RE.findall(text)


def query(question: str, top_k: int | None = None, allowed_collections: list[str] | None = None) -> QueryResult:
    """
    Kérdésre válaszol a tudásbázis alapján.
    allowed_collections: ha meg van adva, csak ezekből a source_tag-ekből keres.
    None esetén minden kollekció elérhető (n8n / bot hívások).
    """
    from qdrant_client.models import Filter, FieldCondition, MatchAny, MatchText

    if top_k is None:
        if settings.llm_provider == "ollama":
            top_k = int(getattr(settings, "ollama_top_k", TOP_K_OLLAMA))
        else:
            top_k = TOP_K

    qdrant = QdrantClient(url=settings.qdrant_url)

    # Build collection filter
    query_filter = None
    if allowed_collections is not None:
        if len(allowed_collections) == 0:
            return QueryResult(
                answer="Nincs hozzáférése egyetlen kollekcióhoz sem.",
                sources=[],
                chunks_used=0,
                model=_active_model(),
            )
        query_filter = Filter(
            should=[
                FieldCondition(key="source_tag", match=MatchAny(any=allowed_collections)),
                FieldCondition(key="source",     match=MatchAny(any=allowed_collections)),
            ]
        )

    # Hostname keyword pre-filter: bypass vector search for exact FQDN lookups
    hostnames = _extract_hostnames(question)
    hits = []
    if hostnames:
        for hostname in hostnames:
            text_filter = Filter(must=[FieldCondition(key="text", match=MatchText(text=hostname))])
            if query_filter:
                combined = Filter(must=[query_filter, text_filter])
            else:
                combined = text_filter
            scroll_hits, _ = qdrant.scroll(
                collection_name=COLLECTION,
                scroll_filter=combined,
                limit=top_k,
                with_payload=True,
                with_vectors=False,
            )
            hits.extend(scroll_hits)

    # Fall back to vector search if keyword search found nothing
    if not hits:
        # 1. Kérdés vektorizálása
        q_vec = _embed_query(question)

        # 2. Keresés a vektoros adatbázisban (3x több találat a re-rankinghoz)
        hits = qdrant.query_points(
            collection_name=COLLECTION,
            query=q_vec,
            limit=top_k * 3,
            with_payload=True,
            query_filter=query_filter,
        ).points

        # Priority-alapú re-ranking: cosine + per-chunk priority + source-type boost
        def _boosted_score(hit) -> float:
            p      = hit.payload.get("priority", 1)
            source = hit.payload.get("source", "")
            return hit.score * (1 + (p - 1) * PRIORITY_BOOST) + _source_boost(source)

        hits = sorted(hits, key=_boosted_score, reverse=True)[:top_k]

        # Keyword fallback: if vector results poorly cover the query terms, supplement with text search
        query_words = [w for w in question.lower().split() if len(w) > 5]
        existing_ids = {h.id for h in hits}
        hits_with_keyword = [h for h in hits if any(w in (h.payload.get("text") or "").lower() for w in query_words)]
        keyword_hits = 0
        if query_words and len(hits_with_keyword) < 3:
            try:
                scroll_hits, _ = qdrant.scroll(
                    collection_name=COLLECTION,
                    scroll_filter=Filter(must=[FieldCondition(key="text", match=MatchText(text=query_words[0]))]),
                    limit=10,
                    with_payload=True,
                    with_vectors=False,
                )
                new_hits = [h for h in scroll_hits if h.id not in existing_ids]
                keyword_hits = len(new_hits)
                hits = hits + new_hits
            except Exception:
                pass

        import structlog as _sl
        _sl.get_logger().info("retrieval", vector_hits=len(hits) - keyword_hits, keyword_hits=keyword_hits)

    if not hits:
        return QueryResult(
            answer="A tudásbázis még üres, vagy nem találtam releváns dokumentumot.",
            sources=[],
            chunks_used=0,
            model=_active_model(),
        )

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

    # 4. LLM hívás
    answer = _ask_llm(
        system=SYSTEM_PROMPT,
        user=f"Kontextus (releváns dokumentumrészletek):\n\n{context}\n\nKérdés: {question}",
    )

    return QueryResult(
        answer=answer,
        sources=sources,
        chunks_used=len(hits),
        model=_active_model(),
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