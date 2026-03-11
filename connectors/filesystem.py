"""
File System Connector
- Scans configured directories for supported file types
- Extracts text from PDF, DOCX, TXT, MD, XLSX, CSV
- Uses inotify (Linux) / polling fallback for real-time watching
- Re-ingests only changed/new files using mtime tracking
"""
import asyncio
import csv
import hashlib
import io
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Optional

import structlog

from config.settings import settings
from connectors.base import BaseConnector, IngestionResult
from core.chunker import chunk_text
from core.qdrant_store import qdrant
from core.runtime_config import effective

log = structlog.get_logger()

# Persistent mtime cache to skip unchanged files
MTIME_CACHE_FILE = ".databridge_fs_cache.json"

INVOICE_FILENAME_PATTERNS = [
    "invoice", "szamla", r"sz[aá]mla", "rechnung",
    "opex", "capex", "capit", "tsfi", "erp",
    r"\d{6,}",         # pure long-number filenames like 4704447.pdf
    r"^bk-\d+",        # BK-2024-41 style
    r"^c490_",         # C490_... style
    r"^\d{2}-\d{6}",   # 40-272191... style
    r"cc\d{4}",        # CC2024... style
]

INVOICE_CONTENT_SIGNALS = [
    # Hungarian
    "fizetendő összeg", "számlaszám", "számla szám",
    "kiállítás dátuma", "teljesítés dátuma",
    "bankszámlaszám", "áfa alapja", "áfa összege",
    "nettó összeg", "bruttó összeg", "végösszeg",
    # English
    "invoice number", "invoice date", "amount due",
    "payment due", "bill to", "remit to",
    "subtotal", "tax invoice", "vat number",
    # Universal
    "iban", "swift", "bic",
    r"\d+\s*(huf|eur|usd|ft)\b",
]

KEEPER_FILENAME_PATTERNS = [
    # English
    "install", "setup", "config", "admin", "guide",
    "manual", "readme", "howto", "how-to",
    "specification", "spec", "description",
    "test_plan", "testplan", "test_case", "testcase",
    "procedure", "runbook", "playbook",
    "architecture", "design", "overview",
    "release_note", "changelog", "migration",
    # Hungarian
    "telepítés", "telepites", "konfiguráció", "konfiguracio",
    "leírás", "leiras", "útmutató", "utmutato",
    "kézikönyv", "kezikonyv", "műszaki", "muszaki",
    "rendszer", "specifikáció", "specifikacio",
    "teszt", "tesztterv", "folyamat",
    "dokumentáció", "dokumentacio",
]

KEEPER_CONTENT_SIGNALS = [
    # English - document purpose indicators
    "this document", "this guide", "this manual",
    "this specification", "this procedure",
    "purpose of this", "scope of this",
    "table of contents", "introduction",
    "prerequisites", "requirements",
    "step 1", "step 2", "step 3",
    "installation", "configuration",
    "administrator", "admin guide",
    "test case", "test scenario", "test description",
    "expected result", "actual result",
    "version history", "document history",
    "chapter", "section",
    # Hungarian - document purpose indicators
    "ez a dokumentum", "jelen dokumentum",
    "útmutató", "leírás célja", "dokumentum célja",
    "tartalomjegyzék", "bevezetés", "bevezető",
    "előfeltételek", "követelmények",
    "telepítési lépések", "konfigurációs lépések",
    "rendszergazda", "adminisztrátor",
    "teszteset", "teszt leírás", "tesztterv",
    "elvárt eredmény", "verzióhistória",
    "fejezet", "szakasz",
    # Technical signals (language-neutral)
    "server", "database", "network", "firewall",
    "ip address", "port", "hostname",
    "username", "password", "credential",
    "backup", "restore", "deployment",
    "api", "endpoint", "authentication",
]


_NEVER_INVOICE_KEYWORDS = [
    "install", "guide", "manual", "config", "admin",
    "setup", "readme", "spec", "description", "leírás",
    "útmutató", "kézikönyv", "telepítés", "rendszerfelmérés",
    "felmérés", "dokumentáció", "architecture", "overview",
]


def _looks_like_invoice(path: Path, text: str) -> bool:
    """Return True if the file appears to be an invoice that should be skipped."""
    import re
    stem = path.stem.lower()

    # Safety: keeper filenames are never invoices regardless of content
    if any(kw in stem for kw in _NEVER_INVOICE_KEYWORDS):
        return False

    for pattern in INVOICE_FILENAME_PATTERNS:
        if re.search(pattern, stem):
            return True
    sample = text[:3000].lower()
    hits = sum(1 for sig in INVOICE_CONTENT_SIGNALS if re.search(sig, sample))
    return hits >= 3


def _looks_like_keeper(path: Path, text: str) -> bool:
    """Return True if file is definitely a document we want to keep."""
    stem = path.stem.lower()
    for pattern in KEEPER_FILENAME_PATTERNS:
        if pattern in stem:
            log.info("fs_activity", action="accepted_filename", filename=path.name, path=str(path))
            return True
    sample = text[:5000].lower()
    hits = sum(1 for sig in KEEPER_CONTENT_SIGNALS if sig in sample)
    if hits >= 4:
        log.info("fs_activity", action="accepted_content", filename=path.name, signals=hits, path=str(path))
        return True
    return False


def _is_relevant_document(path: Path, text: str) -> bool:
    # Step 1: Invoice check — definite reject
    if settings.fs_filter_invoices and _looks_like_invoice(path, text):
        log.info("fs_activity", action="rejected_invoice", filename=path.name, path=str(path))
        return False

    # Step 2: Keeper check — definite accept
    if settings.fs_relevance_filter and _looks_like_keeper(path, text):
        return True

    # Step 3: Ambiguous — reject by default to keep knowledge base clean
    if settings.fs_relevance_filter:
        if settings.fs_filter_dry_run:
            log.info("fs_activity", action="dryrun_ambiguous", filename=path.name, path=str(path))
            return True
        log.info("fs_activity", action="rejected_ambiguous", filename=path.name, path=str(path))
        return False

    # Filter disabled — accept everything
    return True


def _load_mtime_cache() -> Dict[str, float]:
    if os.path.exists(MTIME_CACHE_FILE):
        try:
            with open(MTIME_CACHE_FILE) as f:
                return json.load(f)
        except Exception:
            pass
    return {}


def _save_mtime_cache(cache: Dict[str, float]):
    with open(MTIME_CACHE_FILE, "w") as f:
        json.dump(cache, f)


def extract_text(path: Path) -> Optional[str]:
    """Extract plain text from a file based on extension."""
    ext = path.suffix.lower().lstrip(".")

    try:
        if ext in ("txt", "md"):
            return path.read_text(encoding="utf-8", errors="replace")

        elif ext == "pdf":
            from pypdf import PdfReader
            reader = PdfReader(str(path))
            pages = [page.extract_text() or "" for page in reader.pages]
            return "\n\n".join(pages)

        elif ext == "docx":
            from docx import Document
            doc = Document(str(path))
            paragraphs = [p.text for p in doc.paragraphs if p.text.strip()]
            # Also extract tables
            table_texts = []
            for table in doc.tables:
                rows = []
                for row in table.rows:
                    rows.append(" | ".join(cell.text.strip() for cell in row.cells))
                table_texts.append("\n".join(rows))
            return "\n\n".join(paragraphs + table_texts)

        elif ext == "xlsx":
            import openpyxl
            wb = openpyxl.load_workbook(str(path), data_only=True)
            sheets_text = []
            for sheet in wb.worksheets:
                rows = []
                for row in sheet.iter_rows(values_only=True):
                    cells = [str(c) if c is not None else "" for c in row]
                    if any(cells):
                        rows.append(" | ".join(cells))
                sheets_text.append(f"Sheet: {sheet.title}\n" + "\n".join(rows))
            return "\n\n".join(sheets_text)

        elif ext == "csv":
            text = path.read_text(encoding="utf-8", errors="replace")
            reader = csv.DictReader(io.StringIO(text))
            rows = []
            for row in reader:
                parts = [f"{k}: {v}" for k, v in row.items() if v]
                rows.append(" | ".join(parts))
            return "\n".join(rows)

    except Exception as e:
        log.error("Text extraction failed", path=str(path), error=str(e))
        return None


class FilesystemConnector(BaseConnector):
    source_name = "filesystem"

    def is_configured(self) -> bool:
        return bool(settings.fs_watch_dir_list)

    async def ingest(self) -> IngestionResult:
        mtime_cache = _load_mtime_cache()
        raw_exts = effective("fs_extensions") or settings.fs_extensions
        extensions = set(s.strip().lower() for s in raw_exts.split(",") if s.strip())

        total_docs = 0
        total_chunks = 0
        errors = 0
        skipped = 0

        raw_dirs = effective("fs_watch_dirs") or settings.fs_watch_dirs
        watch_dir_list = [s.strip() for s in raw_dirs.split(",") if s.strip()]
        for watch_dir in watch_dir_list:
            root = Path(watch_dir)
            if not root.exists():
                log.warning("Watch directory not found", path=str(root))
                continue

            for path in root.rglob("*"):
                if not path.is_file():
                    continue
                if path.suffix.lower().lstrip(".") not in extensions:
                    continue
                # Skip hidden files
                if any(part.startswith(".") for part in path.parts):
                    continue

                file_key = str(path.resolve())
                mtime = path.stat().st_mtime

                if mtime_cache.get(file_key) == mtime:
                    skipped += 1
                    log.info("fs_activity", action="skipped_unchanged", filename=path.name)
                    continue

                text = extract_text(path)
                if not text or not text.strip():
                    log.info("No text extracted, skipping", path=file_key)
                    mtime_cache[file_key] = mtime
                    continue

                if settings.fs_relevance_filter and not _is_relevant_document(path, text):
                    log.info("Skipping irrelevant document", path=path.name)
                    mtime_cache[file_key] = mtime
                    continue

                doc_id = f"file::{hashlib.md5(file_key.encode()).hexdigest()}"
                chunks = chunk_text(text)

                qdrant.delete_by_doc_id(self.source_name, doc_id)
                upserted = qdrant.upsert_chunks(
                    source=self.source_name,
                    source_id=file_key,
                    doc_id=doc_id,
                    title=path.name,
                    chunks=[c.text for c in chunks],
                    timestamp=datetime.fromtimestamp(mtime, tz=timezone.utc).isoformat(),
                    metadata={
                        "path": file_key,
                        "extension": path.suffix,
                        "size_bytes": path.stat().st_size,
                        "directory": str(path.parent),
                    },
                )
                mtime_cache[file_key] = mtime
                total_chunks += upserted
                total_docs += 1
                log.info("chunk_progress", source=self.source_name,
                         title=path.name, chunks=upserted,
                         total_docs_done=total_docs, total_chunks_done=total_chunks)
                log.info("fs_activity", action="ingested", filename=path.name, chunks=upserted, path=str(path))

        _save_mtime_cache(mtime_cache)
        log.info("Filesystem scan complete", processed=total_docs, skipped=skipped, errors=errors)

        return IngestionResult(
            source=self.source_name,
            success=True,
            docs_processed=total_docs,
            chunks_upserted=total_chunks,
            errors=errors,
            details={"skipped_unchanged": skipped},
        )


async def watch_filesystem():
    """
    Real-time file watcher using watchdog (cross-platform).
    Falls back gracefully if watchdog is not installed.
    Install: pip install watchdog
    """
    try:
        from watchdog.events import FileSystemEventHandler
        from watchdog.observers import Observer

        connector = FilesystemConnector()
        extensions = set(settings.fs_extension_list)

        class Handler(FileSystemEventHandler):
            def on_modified(self, event):
                if event.is_directory:
                    return
                path = Path(event.src_path)
                if path.suffix.lower().lstrip(".") in extensions:
                    log.info("File changed, re-ingesting", path=path.name)
                    asyncio.run(connector.ingest())

            def on_created(self, event):
                self.on_modified(event)

        observer = Observer()
        watched = []
        for watch_dir in settings.fs_watch_dir_list:
            try:
                p = Path(watch_dir)
                if not p.exists():
                    log.warning("Watch directory unavailable, skipping", path=watch_dir)
                    continue
                observer.schedule(Handler(), watch_dir, recursive=True)
                watched.append(watch_dir)
            except Exception as e:
                log.warning("Could not schedule watcher for path", path=watch_dir, error=str(e))

        if not watched:
            log.warning("No accessible watch directories — file watcher not started")
            return

        try:
            observer.start()
        except Exception as e:
            log.warning("File watcher failed to start", error=str(e))
            return
        log.info("File watcher started", dirs=watched)

        try:
            while True:
                await asyncio.sleep(1)
        finally:
            observer.stop()
            observer.join()

    except ImportError:
        log.warning("watchdog not installed — real-time file watching disabled. pip install watchdog")
