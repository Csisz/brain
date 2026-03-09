"""
Gmail Connector
- OAuth2 via same credentials.json (needs Gmail readonly scope added)
- Fetches emails from the past N days
- Extracts subject, sender, body text, and inline attachment text (PDF/DOCX)
- Threads grouped as single documents
"""
import base64
import email
import io
import os
from datetime import datetime, timedelta, timezone
from email.header import decode_header
from typing import Optional

import structlog
from google.auth.transport.requests import Request
from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import InstalledAppFlow
from googleapiclient.discovery import build

from config.settings import settings
from connectors.base import BaseConnector, IngestionResult
from core.runtime_config import effective
from core.chunker import chunk_text
from core.qdrant_store import qdrant

log = structlog.get_logger()

SCOPES = [
    "https://www.googleapis.com/auth/gmail.readonly",
    "https://www.googleapis.com/auth/spreadsheets.readonly",  # shared token
]

# Token file is shared with Sheets connector — both scopes in one token
GMAIL_TOKEN_FILE = "token_google.json"


def _get_gmail_creds() -> Optional[Credentials]:
    creds = None
    token_file = settings.google_token_file  # shared token
    cred_file = settings.google_credentials_file

    if os.path.exists(token_file):
        creds = Credentials.from_authorized_user_file(token_file, SCOPES)

    if not creds or not creds.valid:
        if creds and creds.expired and creds.refresh_token:
            creds.refresh(Request())
        else:
            if not os.path.exists(cred_file):
                raise FileNotFoundError(f"Google credentials not found: {cred_file}")
            flow = InstalledAppFlow.from_client_secrets_file(cred_file, SCOPES)
            creds = flow.run_local_server(port=0)
        with open(token_file, "w") as f:
            f.write(creds.to_json())
    return creds


def _decode_header_value(val: str) -> str:
    parts = decode_header(val)
    decoded = []
    for part, enc in parts:
        if isinstance(part, bytes):
            decoded.append(part.decode(enc or "utf-8", errors="replace"))
        else:
            decoded.append(part)
    return "".join(decoded)


def _extract_body(payload: dict) -> str:
    """Recursively extract plain text from email payload."""
    mime_type = payload.get("mimeType", "")
    body_data = payload.get("body", {}).get("data")

    if body_data and mime_type == "text/plain":
        return base64.urlsafe_b64decode(body_data).decode("utf-8", errors="replace")

    parts = payload.get("parts", [])
    for part in parts:
        text = _extract_body(part)
        if text:
            return text
    return ""


def _extract_attachment_text(data: bytes, mime_type: str) -> str:
    """Extract text from PDF or DOCX attachments."""
    try:
        if "pdf" in mime_type:
            from pypdf import PdfReader
            reader = PdfReader(io.BytesIO(data))
            return "\n".join(page.extract_text() or "" for page in reader.pages)
        elif "docx" in mime_type or "word" in mime_type:
            from docx import Document
            doc = Document(io.BytesIO(data))
            return "\n".join(p.text for p in doc.paragraphs if p.text)
    except Exception as e:
        log.warning("Attachment extraction failed", error=str(e))
    return ""


class GmailConnector(BaseConnector):
    source_name = "gmail"

    def is_configured(self) -> bool:
        return os.path.exists(settings.google_credentials_file)

    async def ingest(self) -> IngestionResult:
        creds = _get_gmail_creds()
        service = build("gmail", "v1", credentials=creds)
        messages_api = service.users().messages()
        threads_api = service.users().threads()

        # Build Gmail query string from settings + runtime overrides
        days_back = effective("gmail_days_back") or settings.gmail_days_back
        since = (datetime.now(timezone.utc) - timedelta(days=int(days_back)))
        query = f"after:{since.strftime('%Y/%m/%d')}"

        label = effective("gmail_label_filter") or settings.gmail_label_filter
        if label:
            query += f" label:{label}"

        filter_to = effective("gmail_filter_to") or None
        if filter_to and filter_to != "None":
            query += f" to:{filter_to}"

        filter_from = effective("gmail_filter_from") or None
        if filter_from and filter_from != "None":
            query += f" from:{filter_from}"

        filter_subject = effective("gmail_filter_subject") or None
        if filter_subject and filter_subject != "None":
            query += f" subject:{filter_subject}"

        log.info("Gmail query", query=query)

        # Fetch thread list
        thread_ids = []
        page_token = None
        while True:
            resp = threads_api.list(
                userId="me", q=query, pageToken=page_token, maxResults=500
            ).execute()
            thread_ids.extend([t["id"] for t in resp.get("threads", [])])
            page_token = resp.get("nextPageToken")
            if not page_token:
                break

        log.info("Gmail threads found", count=len(thread_ids))

        total_docs = 0
        total_chunks = 0
        errors = 0

        for thread_id in thread_ids:
            try:
                thread = threads_api.get(userId="me", id=thread_id, format="full").execute()
                messages = thread.get("messages", [])
                if not messages:
                    continue

                # Build thread text
                subject = ""
                sender = ""
                thread_parts = []

                for msg in messages:
                    headers = {h["name"]: h["value"] for h in msg["payload"].get("headers", [])}
                    subj = _decode_header_value(headers.get("Subject", ""))
                    frm = _decode_header_value(headers.get("From", ""))
                    date_str = headers.get("Date", "")

                    if not subject:
                        subject = subj
                    if not sender:
                        sender = frm

                    body = _extract_body(msg["payload"])

                    # Check attachments
                    att_texts = []
                    for part in msg["payload"].get("parts", []):
                        if part.get("filename") and part["body"].get("attachmentId"):
                            att = messages_api.attachments().get(
                                userId="me",
                                messageId=msg["id"],
                                id=part["body"]["attachmentId"],
                            ).execute()
                            att_data = base64.urlsafe_b64decode(att["data"])
                            att_text = _extract_attachment_text(att_data, part.get("mimeType", ""))
                            if att_text:
                                att_texts.append(f"[Attachment: {part['filename']}]\n{att_text}")

                    msg_text = f"From: {frm}\nDate: {date_str}\n\n{body}"
                    if att_texts:
                        msg_text += "\n\n" + "\n\n".join(att_texts)
                    thread_parts.append(msg_text)

                full_text = f"Subject: {subject}\n\n" + "\n\n---\n\n".join(thread_parts)
                doc_id = f"thread::{thread_id}"

                chunks = chunk_text(full_text)
                qdrant.delete_by_doc_id(self.source_name, doc_id)
                upserted = qdrant.upsert_chunks(
                    source=self.source_name,
                    source_id=thread_id,
                    doc_id=doc_id,
                    title=subject or "(no subject)",
                    chunks=[c.text for c in chunks],
                    author=sender,
                    timestamp=datetime.now(timezone.utc).isoformat(),
                    metadata={"thread_id": thread_id, "message_count": len(messages)},
                )
                total_chunks += upserted
                total_docs += 1

            except Exception as e:
                log.error("Thread ingestion failed", thread_id=thread_id, error=str(e))
                errors += 1

        return IngestionResult(
            source=self.source_name,
            success=True,
            docs_processed=total_docs,
            chunks_upserted=total_chunks,
            errors=errors,
        )
