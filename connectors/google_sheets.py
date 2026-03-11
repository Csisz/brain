"""
Google Sheets Connector
- Authenticates via OAuth2 (credentials.json)
- Reads every configured spreadsheet, every sheet tab
- Converts rows to readable text blocks and ingests into Qdrant
"""
import os
from datetime import datetime, timezone
from typing import Optional

import structlog
from google.auth.transport.requests import Request
from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import InstalledAppFlow
from googleapiclient.discovery import build

from config.settings import settings
from connectors.base import BaseConnector, IngestionResult
from core.qdrant_store import qdrant
from core.runtime_config import effective

log = structlog.get_logger()

SCOPES = ["https://www.googleapis.com/auth/spreadsheets.readonly"]


def _get_google_creds(scopes) -> Optional[Credentials]:
    creds = None
    token_file = settings.google_token_file
    cred_file = settings.google_credentials_file

    if os.path.exists(token_file):
        creds = Credentials.from_authorized_user_file(token_file, scopes)

    if not creds or not creds.valid:
        if creds and creds.expired and creds.refresh_token:
            creds.refresh(Request())
        else:
            if not os.path.exists(cred_file):
                raise FileNotFoundError(
                    f"Google credentials file not found: {cred_file}\n"
                    "Download from console.cloud.google.com → APIs → Credentials"
                )
            flow = InstalledAppFlow.from_client_secrets_file(cred_file, scopes)
            # For headless server: use run_console() or set redirect_uri manually
            creds = flow.run_local_server(port=0)

        with open(token_file, "w") as f:
            f.write(creds.to_json())

    return creds


def _rows_to_structured_text(sheet_title: str, headers: list, rows: list) -> str:
    blocks = []
    last_seen = {}

    for row in rows:
        parts = []
        for i, header in enumerate(headers):
            val = row[i].strip() if i < len(row) and row[i] else ""
            if val:
                last_seen[i] = val
            elif i in last_seen:
                val = last_seen[i]
            if val and header and header.strip():
                parts.append(f"{header.strip()}: {val}")
        if parts:
            blocks.append(f"[{sheet_title}] " + " | ".join(parts))

    return "\n\n".join(blocks)


def _chunk_rows(blocks: list) -> list:
    """One chunk per row block — every row is independently searchable."""
    return [block for block in blocks if block.strip()]


class GoogleSheetsConnector(BaseConnector):
    source_name = "google_sheets"

    def is_configured(self) -> bool:
        return bool(settings.sheets_id_list)

    async def ingest(self) -> IngestionResult:
        creds = _get_google_creds(SCOPES)
        service = build("sheets", "v4", credentials=creds)
        api = service.spreadsheets()

        total_docs = 0
        total_chunks = 0
        errors = 0

        raw_ids = effective("sheets_ids") or settings.sheets_ids
        sheet_id_list = [s.strip() for s in raw_ids.split(",") if s.strip()]
        for spreadsheet_id in sheet_id_list:
            try:
                # Get spreadsheet metadata
                meta = api.get(spreadsheetId=spreadsheet_id).execute()
                spreadsheet_title = meta.get("properties", {}).get("title", spreadsheet_id)
                sheets = meta.get("sheets", [])

                for sheet in sheets:
                    sheet_title = sheet["properties"]["title"]
                    doc_id = f"{spreadsheet_id}::{sheet_title}"

                    # Fetch all values
                    result = api.values().get(
                        spreadsheetId=spreadsheet_id,
                        range=sheet_title,
                    ).execute()
                    values = result.get("values", [])

                    if len(values) < 2:
                        log.info("Sheet empty or header-only, skipping", sheet=sheet_title)
                        continue

                    headers = values[0]
                    rows = values[1:]

                    blocks = _rows_to_structured_text(sheet_title, headers, rows).split("\n\n")
                    log.info("blocks generated", sheet=sheet_title, blocks=len(blocks), rows=len(rows))
                    chunk_texts = _chunk_rows(blocks)
                    log.info("about to upsert", sheet=sheet_title, chunk_count=len(chunk_texts))

                    # Delete old version before re-inserting
                    qdrant.delete_by_doc_id(self.source_name, doc_id)

                    upserted = 0
                    for idx, chunk in enumerate(chunk_texts):
                        # Use first field value of first row in this chunk as title preview
                        first_line = chunk.split("\n")[0]
                        first_val = first_line.split("|")[0].strip() if "|" in first_line else first_line[:60]
                        chunk_title = f"{spreadsheet_title} / {sheet_title} — {first_val}"
                        upserted += qdrant.upsert_chunks(
                            source=self.source_name,
                            source_id=f"{doc_id}::{idx}",
                            doc_id=doc_id,
                            title=chunk_title,
                            chunks=[chunk],
                            url=f"https://docs.google.com/spreadsheets/d/{spreadsheet_id}",
                            timestamp=datetime.now(timezone.utc).isoformat(),
                            metadata={
                                "spreadsheet_id": spreadsheet_id,
                                "sheet_title": sheet_title,
                                "row_count": len(rows),
                                "chunk_index": idx,
                            },
                        )
                    total_chunks += upserted
                    total_docs += 1
                    log.info("chunk_progress", source=self.source_name,
                             title=sheet_title, chunks=upserted,
                             total_docs_done=total_docs, total_chunks_done=total_chunks)
                    log.info("Sheet ingested", title=sheet_title, rows=len(rows), chunks=upserted)

            except Exception as e:
                log.error("Failed to ingest spreadsheet", id=spreadsheet_id, error=str(e))
                errors += 1

        return IngestionResult(
            source=self.source_name,
            success=errors == 0 or total_docs > 0,
            docs_processed=total_docs,
            chunks_upserted=total_chunks,
            errors=errors,
        )
