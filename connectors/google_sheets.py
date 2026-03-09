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
from core.chunker import chunk_text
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


def _rows_to_text(sheet_title: str, headers: list, rows: list) -> str:
    """Convert sheet rows into readable text chunks."""
    lines = [f"Sheet: {sheet_title}", ""]
    for row in rows:
        parts = []
        for i, val in enumerate(row):
            if val:
                header = headers[i] if i < len(headers) else f"Col{i+1}"
                parts.append(f"{header}: {val}")
        if parts:
            lines.append(" | ".join(parts))
    return "\n".join(lines)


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

                    text = _rows_to_text(sheet_title, headers, rows)
                    chunks = chunk_text(text)
                    chunk_texts = [c.text for c in chunks]

                    # Delete old version before re-inserting
                    qdrant.delete_by_doc_id(self.source_name, doc_id)

                    upserted = qdrant.upsert_chunks(
                        source=self.source_name,
                        source_id=doc_id,
                        doc_id=doc_id,
                        title=f"{spreadsheet_title} / {sheet_title}",
                        chunks=chunk_texts,
                        url=f"https://docs.google.com/spreadsheets/d/{spreadsheet_id}",
                        timestamp=datetime.now(timezone.utc).isoformat(),
                        metadata={
                            "spreadsheet_id": spreadsheet_id,
                            "sheet_title": sheet_title,
                            "row_count": len(rows),
                        },
                    )
                    total_chunks += upserted
                    total_docs += 1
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
