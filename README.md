# Job Matching Tool

Match resumes against job emails fetched from your mail server (Roundcube / cPanel Webmail) via IMAP. Upload a ZIP of resumes organized by tech stack and get an Excel sheet with ranked matches, missing skills, and draft reply messages.

## Quick Start

### 1. Clone the repo

```bash
git clone https://github.com/pavankonakalla/Marketing-Tool.git
cd Marketing-Tool
```

### 2. Install Python 3.11+

Download from https://www.python.org/downloads/

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Create a `.env` file

Create a file named `.env` in the project root with your mail server credentials:

```
IMAP_HOST=mail.yourdomain.com
IMAP_PORT=993
IMAP_EMAIL=you@yourdomain.com
IMAP_PASSWORD=your_email_password
```

**How to find your IMAP settings:**
- Log in to your cPanel → **Email Accounts** → **Connect Devices** (or **Configure Mail Client**)
- Or in Roundcube → **Settings** → **Server Settings**
- The IMAP host is usually `mail.yourdomain.com`
- Port `993` is for SSL (recommended), `143` for non-SSL

> **Important:** Never commit the `.env` file. It is already in `.gitignore`.

### 5. Test the connection

```bash
python Api.py
```

If you see `SUCCESS! Your IMAP credentials are working.`, you're good to go.

## Daily Usage

### Step 1: Fetch and vectorize emails

```bash
python daily_vectorize.py
```

This connects to your mail server via IMAP, fetches today's emails from all folders, skips replies/forwards, converts them into vector embeddings, and saves them in the `vectors/` folder.

Run this once a day (or whenever you want fresh data).

### Step 2: Launch the matching UI

```bash
python -m streamlit run generate_op.py
```

This opens a web UI in your browser.

### Step 3: Upload resumes

Prepare a ZIP file with this structure:

```
resumes.zip
├── Java/
│   ├── john_doe.pdf
│   ├── jane_smith.pdf
├── Python/
│   ├── alice.docx
└── .NET/
    └── bob.pdf
```

Each folder name = tech stack. Each file inside = a resume (PDF or DOCX).

### Step 4: Download results

Click **"Download Full Results (Excel)"** to get one Excel file with:
- One sheet per tech stack folder
- Ranked job matches with similarity scores
- Which resumes match each job
- Resume match summary (e.g. "7/10 in 80-90%")
- Missing skills per resume
- Draft reply message ready to copy-paste

## LinkedIn Profile Finder (Tab 2)

The app also has a **LinkedIn Profile Finder** tab:

1. Paste a **Job Description** into the text box
2. The tool automatically extracts **role, skills, location, and experience** from the JD
3. It searches Google for matching **LinkedIn profiles** (`site:linkedin.com/in/`)
4. Results show **clickable profile links** you can open directly
5. Download the list as an **Excel sheet**

This helps the team quickly find candidates on LinkedIn without manually searching.

## Project Structure

```
Marketing-Tool/
├── .env                  # Your IMAP credentials (DO NOT commit)
├── .gitignore            # Excludes .env, vectors/, __pycache__/
├── requirements.txt      # Python dependencies
├── Api.py                # Test IMAP connectivity
├── Ingestion.py          # Quick test — fetch sample emails
├── daily_vectorize.py    # Fetch emails via IMAP + vectorize
├── generate_op.py        # Streamlit UI for resume matching
├── processor.py          # LLM-based structured data extraction
├── vectors/              # Auto-created — stores daily vector files
│   └── vectors_YYYY-MM-DD.jsonl
└── README.md
```

## File Descriptions

| File | Purpose |
|---|---|
| `daily_vectorize.py` | Connects to mail server via IMAP, fetches emails, creates vector embeddings |
| `generate_op.py` | Streamlit web UI — upload resumes, view matches, download Excel |
| `Api.py` | One-time helper to verify your IMAP connection works |
| `Ingestion.py` | Quick test script to fetch and display 10 sample emails |
| `processor.py` | Uses OpenAI to extract structured job data (role, skills, experience) |
| `requirements.txt` | Python package dependencies |

## Environment Variables

All credentials are stored in the `.env` file and loaded automatically.

| Variable | Required | Default | Description |
|---|---|---|---|
| `IMAP_HOST` | Yes | — | Mail server hostname (e.g. `mail.yourdomain.com`) |
| `IMAP_PORT` | No | `993` | IMAP port (993 for SSL, 143 for non-SSL) |
| `IMAP_EMAIL` | Yes | — | Your full email address |
| `IMAP_PASSWORD` | Yes | — | Your email password |

## Troubleshooting

| Problem | Solution |
|---|---|
| `Connection failed` | Check `IMAP_HOST` — try `mail.yourdomain.com` |
| `Login failed` | Verify email and password in `.env` |
| `No emails found` | Make sure IMAP is enabled in your cPanel email settings |
| `No job vectors found` | Run `python daily_vectorize.py` before launching the UI |
| `Module not found` | Run `pip install -r requirements.txt` |

## Notes

- Never commit `.env` or credentials to the repo
- Vectors are stored locally in `vectors/` (excluded from git)
- Each team member should create their own `.env` with their credentials
- The tool uses `all-MiniLM-L6-v2` for embeddings — runs locally, no API key needed
- Works with any IMAP-compatible mail server (Roundcube, cPanel, Horde, etc.)
