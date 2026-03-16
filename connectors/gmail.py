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
import re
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


_INVOICE_ATT_PATTERNS = [
    r"\d{6,}",                        # long numeric sequences
    r"BK[-_]\d+",                     # BK-style invoice numbers
    r"C490_",                         # SAP invoice prefix
    r"CC\d{4}",                       # cost-centre codes
    r"(?i)invoice",
    r"(?i)szamla",                    # Hungarian: számla
    r"(?i)factur",
    r"(?i)receipt",
]
_INVOICE_ATT_RE = [re.compile(p) for p in _INVOICE_ATT_PATTERNS]

_NEVER_INVOICE_ATT_KEYWORDS = [
    "contract", "agreement", "specification", "plan", "report", "minutes",
    "protocol", "documentation", "handbook", "guide", "readme",
    "szerzodes", "megallapodas", "specifikacio", "jelentes",
]


def _looks_like_invoice_filename(filename: str) -> bool:
    name = filename.lower()
    if any(kw in name for kw in _NEVER_INVOICE_ATT_KEYWORDS):
        return False
    return any(r.search(filename) for r in _INVOICE_ATT_RE)


def _extract_attachment_text(data: bytes, mime_type: str, filename: str) -> str:
    """Extract text from email attachments — supports PDF, DOCX, XLSX, CSV, TXT, MSG."""
    try:
        ext = filename.rsplit(".", 1)[-1].lower() if "." in filename else ""

        # PDF
        if "pdf" in mime_type or ext == "pdf":
            from pypdf import PdfReader
            reader = PdfReader(io.BytesIO(data))
            return "\n".join(page.extract_text() or "" for page in reader.pages)

        # DOCX
        elif "docx" in mime_type or "word" in mime_type or ext == "docx":
            from docx import Document
            doc = Document(io.BytesIO(data))
            paragraphs = [p.text for p in doc.paragraphs if p.text.strip()]
            table_texts = []
            for table in doc.tables:
                for row in table.rows:
                    table_texts.append(" | ".join(c.text.strip() for c in row.cells))
            return "\n".join(paragraphs + table_texts)

        # XLSX
        elif "excel" in mime_type or "spreadsheet" in mime_type or ext == "xlsx":
            import openpyxl
            wb = openpyxl.load_workbook(io.BytesIO(data), data_only=True)
            rows = []
            for sheet in wb.worksheets:
                rows.append(f"Sheet: {sheet.title}")
                for row in sheet.iter_rows(values_only=True):
                    cells = [str(c) for c in row if c is not None]
                    if cells:
                        rows.append(" | ".join(cells))
            return "\n".join(rows)

        # CSV
        elif "csv" in mime_type or ext == "csv":
            import csv
            text = data.decode("utf-8", errors="replace")
            reader = csv.DictReader(io.StringIO(text))
            return "\n".join(
                " | ".join(f"{k}: {v}" for k, v in row.items() if v)
                for row in reader
            )

        # TXT / plain text
        elif "text/plain" in mime_type or ext in ("txt", "md", "log"):
            return data.decode("utf-8", errors="replace")

        # MSG (Outlook email as attachment)
        elif ext == "msg":
            try:
                import extract_msg
                msg_obj = extract_msg.Message(io.BytesIO(data))
                return f"Subject: {msg_obj.subject}\nFrom: {msg_obj.sender}\n\n{msg_obj.body}"
            except ImportError:
                log.warning("extract_msg not installed, skipping .msg attachment")
                return ""

        else:
            log.info("Unsupported attachment type", mime_type=mime_type, filename=filename)
            return ""

    except Exception as e:
        log.warning("Attachment extraction failed", filename=filename, error=str(e))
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
                first_to = ""
                first_cc = ""
                first_date = ""
                thread_parts = []
                all_participants: set = set()
                all_senders = []
                all_dates = []

                for msg in messages:
                    headers = {h["name"]: h["value"] for h in msg["payload"].get("headers", [])}
                    subj = _decode_header_value(headers.get("Subject", ""))
                    frm = _decode_header_value(headers.get("From", ""))
                    to_str = _decode_header_value(headers.get("To", ""))
                    cc_str = _decode_header_value(headers.get("Cc", ""))
                    date_str = headers.get("Date", "")

                    if not subject:
                        subject = subj
                    if not sender:
                        sender = frm
                    if not first_to:
                        first_to = to_str
                    if not first_cc:
                        first_cc = cc_str
                    if not first_date:
                        first_date = date_str

                    if frm:
                        all_participants.add(frm)
                        all_senders.append(frm)
                    for addr in to_str.split(","):
                        addr = addr.strip()
                        if addr:
                            all_participants.add(addr)
                    for addr in cc_str.split(","):
                        addr = addr.strip()
                        if addr:
                            all_participants.add(addr)
                    if date_str:
                        all_dates.append(date_str)

                    body = _extract_body(msg["payload"])

                    # Check attachments
                    att_texts = []
                    for part in msg["payload"].get("parts", []):
                        if part.get("filename") and part["body"].get("attachmentId"):
                            filename = part["filename"]

                            # Skip invoice attachments
                            if _looks_like_invoice_filename(filename):
                                log.info("Skipping invoice attachment",
                                         filename=filename, thread=thread_id)
                                continue

                            att = messages_api.attachments().get(
                                userId="me",
                                messageId=msg["id"],
                                id=part["body"]["attachmentId"],
                            ).execute()
                            att_data = base64.urlsafe_b64decode(att["data"])
                            att_text = _extract_attachment_text(
                                att_data, part.get("mimeType", ""), filename
                            )
                            if att_text:
                                log.info("Attachment extracted",
                                         filename=filename,
                                         chars=len(att_text),
                                         thread=thread_id)
                                att_texts.append(f"[Attachment: {filename}]\n{att_text}")
                            else:
                                log.info("Attachment skipped - no text",
                                         filename=filename, thread=thread_id)

                    msg_text = f"From: {frm}\nTo: {to_str}\nCc: {cc_str}\nDate: {date_str}\nSubject: {subj}\n\n{body}"
                    if att_texts:
                        msg_text += "\n\n" + "\n\n".join(att_texts)
                    thread_parts.append(msg_text)

                participants_str = ", ".join(all_participants)
                header_block = (
                    f"Subject: {subject}\n"
                    f"From: {sender}\n"
                    f"To: {first_to}\n"
                    f"Date: {first_date}\n"
                    f"Participants: {participants_str}\n"
                )
                full_text = header_block + "\n" + "\n\n---\n\n".join(thread_parts)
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
                    metadata={
                        "thread_id": thread_id,
                        "message_count": len(messages),
                        "all_participants": list(all_participants),
                        "all_senders": list(set(all_senders)),
                        "date_range_start": all_dates[0] if all_dates else None,
                        "date_range_end": all_dates[-1] if all_dates else None,
                        "to": first_to,
                        "cc": first_cc,
                    },
                )
                total_chunks += upserted
                total_docs += 1
                log.info("chunk_progress", source=self.source_name,
                         title=subject or "(no subject)", chunks=upserted,
                         total_docs_done=total_docs, total_chunks_done=total_chunks)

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
