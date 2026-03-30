"""
Api.py — One-time helper to verify IMAP connectivity to your mail server (Roundcube / cPanel).
Run this to confirm your credentials and server settings work.
"""

import imaplib
import os

from dotenv import load_dotenv

load_dotenv()

IMAP_HOST = os.getenv("IMAP_HOST", "")
IMAP_PORT = int(os.getenv("IMAP_PORT", "993"))
IMAP_EMAIL = os.getenv("IMAP_EMAIL", "")
IMAP_PASSWORD = os.getenv("IMAP_PASSWORD", "")


def main():
    if not all([IMAP_HOST, IMAP_EMAIL, IMAP_PASSWORD]):
        print("Missing environment variables. Make sure these are set:")
        print("  IMAP_HOST     — your mail server (e.g. mail.yourdomain.com)")
        print("  IMAP_EMAIL    — your full email address")
        print("  IMAP_PASSWORD — your email password")
        print("  IMAP_PORT     — (optional, default 993 for SSL)")
        return

    print(f"Connecting to {IMAP_HOST}:{IMAP_PORT} ...")

    try:
        conn = imaplib.IMAP4_SSL(IMAP_HOST, IMAP_PORT)
        print("SSL connection established.")

        conn.login(IMAP_EMAIL, IMAP_PASSWORD)
        print(f"Logged in as {IMAP_EMAIL}")

        status, folders = conn.list()
        if status == "OK":
            print(f"\nFound {len(folders)} mail folders:")
            for f in folders:
                if isinstance(f, bytes):
                    print(f"  {f.decode('utf-8', errors='replace')}")

        status, _ = conn.select("INBOX", readonly=True)
        if status == "OK":
            status, msgs = conn.search(None, "ALL")
            count = len(msgs[0].split()) if msgs[0] else 0
            print(f"\nINBOX has {count} total messages.")

        conn.logout()
        print("\n" + "-" * 40)
        print("SUCCESS! Your IMAP credentials are working.")
        print("You can now run: python daily_vectorize.py")
        print("-" * 40)

    except imaplib.IMAP4.error as e:
        print(f"IMAP Error: {e}")
        print("Check your email/password and make sure IMAP is enabled.")
    except Exception as e:
        print(f"Connection failed: {e}")
        print("Check your IMAP_HOST and IMAP_PORT values.")


if __name__ == "__main__":
    main()
