"""
Base connector — all source connectors inherit from this.
"""
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Dict, Optional
import structlog

log = structlog.get_logger()


@dataclass
class IngestionResult:
    source: str
    success: bool
    docs_processed: int = 0
    chunks_upserted: int = 0
    errors: int = 0
    duration_seconds: float = 0.0
    error_message: Optional[str] = None
    details: Dict[str, Any] = field(default_factory=dict)

    @property
    def summary(self) -> str:
        if not self.success:
            return f"[{self.source}] FAILED: {self.error_message}"
        return (
            f"[{self.source}] OK — {self.docs_processed} docs, "
            f"{self.chunks_upserted} chunks in {self.duration_seconds:.1f}s"
        )


class BaseConnector(ABC):
    """
    Each connector must implement `ingest()` which pulls data from
    the source, chunks it, and upserts into Qdrant via qdrant_store.
    """

    source_name: str = "unknown"

    async def run(self) -> IngestionResult:
        """Wrapper that times the run and catches top-level errors."""
        log.info("Connector starting", source=self.source_name)
        start = datetime.utcnow()
        try:
            result = await self.ingest()
            result.duration_seconds = (datetime.utcnow() - start).total_seconds()
            log.info(result.summary)
            return result
        except Exception as e:
            duration = (datetime.utcnow() - start).total_seconds()
            log.error("Connector failed", source=self.source_name, error=str(e))
            return IngestionResult(
                source=self.source_name,
                success=False,
                error_message=str(e),
                duration_seconds=duration,
            )

    @abstractmethod
    async def ingest(self) -> IngestionResult:
        """Implement per-source ingestion logic."""
        ...

    def is_configured(self) -> bool:
        """Return False if required config is missing — skips gracefully."""
        return True
