"""
Embedding wrapper — supports:
  - local: sentence-transformers (default, no API key needed)
  - openai: text-embedding-3-small / text-embedding-3-large
  - anthropic: voyage-2 via Voyage API
"""
from typing import List
import structlog

from config.settings import settings

log = structlog.get_logger()


class Embedder:
    def __init__(self):
        self.provider = settings.embedding_provider
        self.model_name = settings.embedding_model
        self._model = None
        self._dim: int = 0

    def _load(self):
        if self._model is not None:
            return

        if self.provider == "local":
            from sentence_transformers import SentenceTransformer
            log.info("Loading local embedding model", model=self.model_name)
            self._model = SentenceTransformer(self.model_name)
            self._dim = self._model.get_sentence_embedding_dimension()

        elif self.provider == "openai":
            import openai
            openai.api_key = settings.openai_api_key
            self._model = openai.embeddings
            # Dimensions: text-embedding-3-small=1536, text-embedding-3-large=3072
            self._dim = 1536 if "small" in self.model_name else 3072

        elif self.provider == "anthropic":
            import voyageai
            self._model = voyageai.Client(api_key=settings.voyage_api_key)
            self._dim = 1024  # voyage-2 dimension

        elif self.provider == "ollama":
            # Probe the model to get embedding dimension
            import requests as _req
            r = _req.post(
                f"{settings.ollama_base_url}/api/embeddings",
                json={"model": settings.ollama_embedding_model, "prompt": "ping"},
                timeout=30,
            )
            r.raise_for_status()
            self._dim = len(r.json()["embedding"])
            self._model = settings.ollama_embedding_model  # just the model name string

        else:
            raise ValueError(f"Unknown embedding provider: {self.provider}")

        log.info("Embedder ready", provider=self.provider, dim=self._dim)

    @property
    def dim(self) -> int:
        self._load()
        return self._dim

    def embed(self, texts: List[str]) -> List[List[float]]:
        """Embed a batch of texts. Returns list of float vectors."""
        self._load()

        if not texts:
            return []

        # Batch in chunks of 64 to avoid memory issues
        results = []
        batch_size = 64
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i + batch_size]
            results.extend(self._embed_batch(batch))
        return results

    def _embed_batch(self, texts: List[str]) -> List[List[float]]:
        if self.provider == "local":
            vecs = self._model.encode(texts, show_progress_bar=False, normalize_embeddings=True)
            return vecs.tolist()

        elif self.provider == "openai":
            resp = self._model.create(input=texts, model=self.model_name)
            return [item.embedding for item in resp.data]

        elif self.provider == "anthropic":
            resp = self._model.embed(texts, model=self.model_name or "voyage-2")
            return resp.embeddings

        elif self.provider == "ollama":
            import requests as _req
            vectors = []
            for text in texts:
                r = _req.post(
                    f"{settings.ollama_base_url}/api/embeddings",
                    json={"model": self._model, "prompt": text},
                    timeout=60,
                )
                r.raise_for_status()
                vectors.append(r.json()["embedding"])
            return vectors

    def embed_one(self, text: str) -> List[float]:
        return self.embed([text])[0]


# Singleton
embedder = Embedder()
