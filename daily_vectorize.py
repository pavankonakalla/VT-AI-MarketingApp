"""
daily_vectorize.py
Run this file once a day to:
  1) Fetch recent emails from your mail server via IMAP (Roundcube / cPanel webmail)
  2) Skip replies/forwards — only keep fresh received emails
  3) Convert them into vector embeddings (local model, no API key needed)
  4) Store vectors locally in a JSONL file
"""

import email
import email.utils
import imaplib
import json
import logging
import os
import re
from datetime import datetime, timedelta, timezone
from email.header import decode_header
from pathlib import Path

from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer

load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
IMAP_HOST = os.getenv("IMAP_HOST", "")          # e.g. mail.yourdomain.com
IMAP_PORT = int(os.getenv("IMAP_PORT", "993"))   # 993 for SSL
IMAP_EMAIL = os.getenv("IMAP_EMAIL", "")         # your full email address
IMAP_PASSWORD = os.getenv("IMAP_PASSWORD", "")   # email password

VECTOR_DIR = Path("vectors")
EMBED_MODEL_NAME = "all-MiniLM-L6-v2"

REPLY_PREFIX = re.compile(r"^(re:|fwd?:|fw:)\s*", re.IGNORECASE)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _decode_header_value(raw: str | None) -> str:
    if not raw:
        return ""
    parts = decode_header(raw)
    decoded = []
    for data, charset in parts:
        if isinstance(data, bytes):
            decoded.append(data.decode(charset or "utf-8", errors="replace"))
        else:
            decoded.append(data)
    return " ".join(decoded)


def _extract_email_address(sender: str) -> str:
    match = re.search(r"<([^>]+)>", sender)
    if match:
        return match.group(1)
    if "@" in sender:
        return sender.strip()
    return sender


def _extract_sender_name(sender: str) -> str:
    match = re.match(r'^"?([^"<]+)"?\s*<', sender)
    if match:
        return match.group(1).strip()
    return sender.split("@")[0] if "@" in sender else sender


def _get_body(msg: email.message.Message) -> str:
    """Extract plain-text body from an email message."""
    if msg.is_multipart():
        for part in msg.walk():
            ct = part.get_content_type()
            disp = str(part.get("Content-Disposition", ""))
            if ct == "text/plain" and "attachment" not in disp:
                payload = part.get_payload(decode=True)
                if payload:
                    charset = part.get_content_charset() or "utf-8"
                    return payload.decode(charset, errors="replace")
        for part in msg.walk():
            ct = part.get_content_type()
            disp = str(part.get("Content-Disposition", ""))
            if ct == "text/html" and "attachment" not in disp:
                payload = part.get_payload(decode=True)
                if payload:
                    charset = part.get_content_charset() or "utf-8"
                    html = payload.decode(charset, errors="replace")
                    return re.sub(r"<[^>]+>", " ", html).strip()
    else:
        payload = msg.get_payload(decode=True)
        if payload:
            charset = msg.get_content_charset() or "utf-8"
            text = payload.decode(charset, errors="replace")
            if msg.get_content_type() == "text/html":
                return re.sub(r"<[^>]+>", " ", text).strip()
            return text
    return ""


def _is_reply(subject: str) -> bool:
    return bool(REPLY_PREFIX.match(subject.strip()))


# ---------------------------------------------------------------------------
# IMAP fetch
# ---------------------------------------------------------------------------

def _connect() -> imaplib.IMAP4_SSL:
    log.info("Connecting to %s:%d ...", IMAP_HOST, IMAP_PORT)
    conn = imaplib.IMAP4_SSL(IMAP_HOST, IMAP_PORT)
    conn.login(IMAP_EMAIL, IMAP_PASSWORD)
    log.info("Logged in as %s", IMAP_EMAIL)
    return conn


def _list_folders(conn: imaplib.IMAP4_SSL) -> list[str]:
    """Return folder names available on the server."""
    status, folder_data = conn.list()
    folders = []
    if status == "OK" and folder_data:
        for item in folder_data:
            if isinstance(item, bytes):
                match = re.search(r'"([^"]+)"$|(\S+)$', item.decode("utf-8", errors="replace"))
                if match:
                    folders.append(match.group(1) or match.group(2))
    log.info("Found %d mail folders: %s", len(folders), folders)
    return folders


def _fetch_from_folder(
    conn: imaplib.IMAP4_SSL,
    folder: str,
    since_date: str,
) -> list[dict]:
    """Fetch messages from a single IMAP folder received since `since_date`."""
    try:
        status, _ = conn.select(f'"{folder}"', readonly=True)
        if status != "OK":
            log.warning("Could not select folder '%s'", folder)
            return []
    except imaplib.IMAP4.error as e:
        log.warning("Skipping folder '%s': %s", folder, e)
        return []

    status, msg_ids = conn.search(None, f'(SINCE "{since_date}")')
    if status != "OK" or not msg_ids[0]:
        return []

    id_list = msg_ids[0].split()
    log.info("Folder '%s': %d messages since %s", folder, len(id_list), since_date)

    messages = []
    for mid in id_list:
        status, data = conn.fetch(mid, "(RFC822)")
        if status != "OK" or not data or not data[0]:
            continue
        raw = data[0][1] if isinstance(data[0], tuple) else data[0]
        if not isinstance(raw, bytes):
            continue

        msg = email.message_from_bytes(raw)

        subject = _decode_header_value(msg.get("Subject"))
        from_raw = _decode_header_value(msg.get("From"))
        date_str = msg.get("Date", "")
        message_id = msg.get("Message-ID", mid.decode())

        date_tuple = email.utils.parsedate_to_datetime(date_str) if date_str else None
        received_ms = int(date_tuple.timestamp() * 1000) if date_tuple else 0

        body = _get_body(msg)[:2000]

        messages.append({
            "id": message_id,
            "sender_name": _extract_sender_name(from_raw),
            "sender_email": _extract_email_address(from_raw),
            "subject": subject,
            "body": body,
            "received": received_ms,
            "folder": folder,
            "status": "UNREAD",
            "_subject_raw": subject,
        })

    return messages


def fetch_todays_emails(days_back: int = 1) -> list[dict]:
    """Fetch recent emails via IMAP, skip replies/forwards."""
    conn = _connect()

    since_dt = datetime.now(timezone.utc) - timedelta(days=days_back)
    since_date = since_dt.strftime("%d-%b-%Y")  # IMAP date format: 30-Mar-2026

    folders = _list_folders(conn)
    all_messages = []

    for folder in folders:
        msgs = _fetch_from_folder(conn, folder, since_date)
        all_messages.extend(msgs)

    conn.logout()

    seen_ids = set()
    emails = []
    skipped_replies = 0

    for msg in all_messages:
        msg_id = msg["id"]
        if msg_id in seen_ids:
            continue
        seen_ids.add(msg_id)

        if _is_reply(msg["subject"]):
            skipped_replies += 1
            continue

        msg.pop("_subject_raw", None)
        emails.append(msg)

    log.info(
        "Total: %d emails kept, %d replies skipped",
        len(emails), skipped_replies,
    )
    return emails


# ---------------------------------------------------------------------------
# Vectorisation
# ---------------------------------------------------------------------------

def email_to_text(email_rec: dict) -> str:
    return (
        f"subject: {email_rec['subject']}\n"
        f"sender: {email_rec['sender_name']} ({email_rec['sender_email']})\n"
        f"body: {email_rec['body']}"
    )


def vectorize_emails(emails: list[dict], model: SentenceTransformer) -> list[dict]:
    texts = [email_to_text(e) for e in emails]
    vectors = model.encode(texts, show_progress_bar=True)

    records = []
    for em, vec in zip(emails, vectors):
        records.append({
            "email_id": em["id"],
            "sender_name": em["sender_name"],
            "sender_email": em["sender_email"],
            "subject": em["subject"],
            "status": em["status"],
            "body": em["body"],
            "received": em["received"],
            "folder": em.get("folder", ""),
            "vector": vec.tolist(),
        })
    return records


# ---------------------------------------------------------------------------
# Local storage
# ---------------------------------------------------------------------------

def save_vectors(records: list[dict], date_str: str):
    VECTOR_DIR.mkdir(exist_ok=True)
    out_file = VECTOR_DIR / f"vectors_{date_str}.jsonl"
    with out_file.open("w", encoding="utf-8") as f:
        for row in records:
            f.write(json.dumps(row) + "\n")
    log.info("Saved %d vectors to %s", len(records), out_file)
    return out_file


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def run():
    today_str = datetime.now().strftime("%Y-%m-%d")
    log.info("[1/3] Fetching today's emails (%s) via IMAP...", today_str)
    emails = fetch_todays_emails()

    if not emails:
        log.info("No emails to vectorize. Done.")
        return

    log.info("[2/3] Loading embedding model (%s)...", EMBED_MODEL_NAME)
    model = SentenceTransformer(EMBED_MODEL_NAME)

    log.info("[3/3] Vectorizing %d email(s)...", len(emails))
    records = vectorize_emails(emails, model)

    save_vectors(records, today_str)

    sample = {k: v for k, v in records[0].items() if k != "vector"}
    sample["vector_dim"] = len(records[0]["vector"])
    log.info("Sample record:\n%s", json.dumps(sample, indent=2))


if __name__ == "__main__":
    run()
