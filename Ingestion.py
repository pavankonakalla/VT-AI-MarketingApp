"""
Ingestion.py — Quick test script to fetch a sample of recent emails via IMAP.
Run this to verify you can read emails from your Roundcube / cPanel mail server.
"""

import email
import email.utils
import imaplib
import os
import re
from email.header import decode_header

from dotenv import load_dotenv

load_dotenv()

IMAP_HOST = os.getenv("IMAP_HOST", "")
IMAP_PORT = int(os.getenv("IMAP_PORT", "993"))
IMAP_EMAIL = os.getenv("IMAP_EMAIL", "")
IMAP_PASSWORD = os.getenv("IMAP_PASSWORD", "")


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


def _get_plain_body(msg: email.message.Message) -> str:
    if msg.is_multipart():
        for part in msg.walk():
            if part.get_content_type() == "text/plain" and "attachment" not in str(part.get("Content-Disposition", "")):
                payload = part.get_payload(decode=True)
                if payload:
                    return payload.decode(part.get_content_charset() or "utf-8", errors="replace")[:200]
    else:
        payload = msg.get_payload(decode=True)
        if payload:
            return payload.decode(msg.get_content_charset() or "utf-8", errors="replace")[:200]
    return ""


def fetch_sample_emails(count: int = 10):
    if not all([IMAP_HOST, IMAP_EMAIL, IMAP_PASSWORD]):
        print("Missing environment variables (IMAP_HOST, IMAP_EMAIL, IMAP_PASSWORD).")
        return []

    conn = imaplib.IMAP4_SSL(IMAP_HOST, IMAP_PORT)
    conn.login(IMAP_EMAIL, IMAP_PASSWORD)
    conn.select("INBOX", readonly=True)

    status, msg_ids = conn.search(None, "ALL")
    if status != "OK" or not msg_ids[0]:
        conn.logout()
        return []

    all_ids = msg_ids[0].split()
    recent_ids = all_ids[-count:]
    recent_ids.reverse()

    results = []
    for mid in recent_ids:
        status, data = conn.fetch(mid, "(RFC822 FLAGS)")
        if status != "OK" or not data or not data[0]:
            continue

        raw = data[0][1] if isinstance(data[0], tuple) else data[0]
        if not isinstance(raw, bytes):
            continue

        msg = email.message_from_bytes(raw)
        subject = _decode_header_value(msg.get("Subject"))
        from_raw = _decode_header_value(msg.get("From"))
        body = _get_plain_body(msg)

        flags_line = data[0][0].decode() if isinstance(data[0][0], bytes) else str(data[0][0])
        is_read = "\\Seen" in flags_line

        results.append({
            "subject": subject,
            "sender": from_raw,
            "status": "READ" if is_read else "UNREAD",
            "body": body,
        })

    conn.logout()
    return results


if __name__ == "__main__":
    print("Testing IMAP connection to Roundcube / cPanel mail...")
    results = fetch_sample_emails()

    if results:
        print(f"Successfully found {len(results)} emails.\n")
        for e in results:
            print(f"[{e['status']}] {e['subject']}")
            print(f"    From: {e['sender']}")
            print()
    else:
        print("No emails found. Check your IMAP credentials.")
