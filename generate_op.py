"""
generate_op.py — Streamlit app
Tab 1: Upload a ZIP of resumes → match against saved job-email vectors → download Excel
Tab 2: Paste a JD → find matching LinkedIn profiles via Google → download Excel
"""

import json
import logging
import re
import tempfile
import time
import zipfile
import urllib.parse
from io import BytesIO
from pathlib import Path

import numpy as np
import streamlit as st
from sentence_transformers import SentenceTransformer

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

VECTOR_DIR = Path("vectors")
EMBED_MODEL_NAME = "all-MiniLM-L6-v2"

TECH_SKILLS = {
    "python", "java", "javascript", "typescript", "c#", "c++", "go", "golang",
    "ruby", "rust", "scala", "kotlin", "swift", "php", "perl", "r",
    "sql", "nosql", "mysql", "postgresql", "postgres", "oracle", "mongodb",
    "cassandra", "redis", "elasticsearch", "dynamodb", "sqlite", "snowflake",
    "aws", "azure", "gcp", "google cloud", "ec2", "s3", "lambda", "ecs",
    "eks", "fargate", "cloudformation", "terraform", "ansible", "pulumi",
    "docker", "kubernetes", "k8s", "openshift", "helm", "istio",
    "jenkins", "gitlab", "github actions", "ci/cd", "circleci", "bamboo",
    "azure devops", "ado", "azure pipelines",
    "react", "angular", "vue", "nextjs", "next.js", "nuxt", "svelte",
    "node", "nodejs", "node.js", "express", "fastapi", "flask", "django",
    "spring", "springboot", "spring boot", ".net", "dotnet", "asp.net",
    "html", "css", "sass", "tailwind", "bootstrap",
    "rest", "restful", "graphql", "grpc", "soap", "api",
    "kafka", "rabbitmq", "sqs", "sns", "activemq", "celery",
    "spark", "pyspark", "hadoop", "airflow", "databricks", "etl", "data pipeline",
    "dbt", "delta lake", "data lake", "data warehouse",
    "pandas", "numpy", "scikit-learn", "tensorflow", "pytorch", "keras",
    "machine learning", "deep learning", "nlp", "computer vision", "llm",
    "generative ai", "langchain", "openai", "huggingface",
    "tableau", "power bi", "looker", "grafana", "qlik",
    "git", "jira", "confluence", "agile", "scrum",
    "linux", "unix", "bash", "powershell", "shell scripting",
    "microservices", "serverless", "event-driven",
    "oauth", "jwt", "saml", "sso", "ldap",
    "selenium", "cypress", "playwright", "junit", "pytest", "jest",
    "hive", "pig", "presto", "athena", "redshift", "bigquery",
    "salesforce", "sap", "servicenow", "pega", "appian",
    "splunk", "datadog", "new relic", "prometheus", "elk",
    "figma", "sketch",
    "informatica", "talend", "mulesoft", "apigee",
    "snowpark", "iceberg", "parquet", "avro",
    "neo4j", "graph database", "cosmos db", "cosmosdb",
    "azure data factory", "adf", "azure synapse", "synapse",
    "power automate", "logic apps",
    "ssis", "ssrs", "ssas", "t-sql", "pl/sql",
    "ab initio", "datastage",
    "workday", "peoplesoft", "oracle ebs", "oracle fusion",
    "uipath", "automation anywhere", "blue prism", "rpa",
    "mainframe", "cobol", "jcl", "cics",
}


def _extract_email(sender: str) -> str:
    match = re.search(r"<([^>]+)>", sender)
    if match:
        return match.group(1)
    if "@" in sender:
        return sender.strip()
    return sender


def extract_skills(text: str) -> set[str]:
    text_lower = text.lower()
    found = set()
    for skill in TECH_SKILLS:
        if re.search(rf"\b{re.escape(skill)}\b", text_lower):
            found.add(skill)
    return found


# ---------------------------------------------------------------------------
# Resume parsing
# ---------------------------------------------------------------------------

def _text_from_pdf(file_bytes: bytes) -> str:
    import fitz
    parts = []
    with fitz.open(stream=file_bytes, filetype="pdf") as doc:
        for page in doc:
            parts.append(page.get_text())
    return "\n".join(parts)


def _text_from_docx(file_bytes: bytes) -> str:
    import docx
    with tempfile.NamedTemporaryFile(suffix=".docx", delete=False) as tmp:
        tmp.write(file_bytes)
        tmp_path = tmp.name
    doc = docx.Document(tmp_path)
    return "\n".join(p.text for p in doc.paragraphs)


def parse_resume_bytes(file_bytes: bytes, filename: str) -> str:
    name = filename.lower()
    if name.endswith(".pdf"):
        return _text_from_pdf(file_bytes)
    elif name.endswith(".docx"):
        return _text_from_docx(file_bytes)
    return file_bytes.decode("utf-8", errors="ignore")


# ---------------------------------------------------------------------------
# ZIP extraction — returns {folder_name: [(resume_name, text), ...]}
# ---------------------------------------------------------------------------

def extract_zip(uploaded_zip) -> dict[str, list[tuple[str, str]]]:
    """Parse a ZIP file into {tech_stack_folder: [(filename, resume_text), ...]}."""
    raw = uploaded_zip.read()
    result: dict[str, list[tuple[str, str]]] = {}

    with zipfile.ZipFile(BytesIO(raw)) as zf:
        for entry in zf.namelist():
            if entry.endswith("/"):
                continue
            parts = Path(entry).parts
            if len(parts) < 2:
                folder = "General"
                fname = parts[0]
            else:
                folder = parts[-2]
                fname = parts[-1]

            if not (fname.lower().endswith(".pdf") or fname.lower().endswith(".docx")):
                log.info("Skipping non-resume file: %s", entry)
                continue

            file_bytes = zf.read(entry)
            try:
                text = parse_resume_bytes(file_bytes, fname)
            except Exception as e:
                log.warning("Could not parse %s: %s", entry, e)
                continue

            result.setdefault(folder, []).append((fname, text))

    log.info("ZIP extracted — %d folders, %d total resumes",
             len(result), sum(len(v) for v in result.values()))
    return result


# ---------------------------------------------------------------------------
# Vector helpers
# ---------------------------------------------------------------------------

def load_all_vectors() -> list[dict]:
    records = []
    if not VECTOR_DIR.exists():
        return records
    for jf in sorted(VECTOR_DIR.glob("*.jsonl")):
        with jf.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    records.append(json.loads(line))
    log.info("Loaded %d total vectors from %s", len(records), VECTOR_DIR)
    return records


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    dot = np.dot(a, b)
    norm = np.linalg.norm(a) * np.linalg.norm(b)
    if norm == 0:
        return 0.0
    return float(dot / norm)


def match_resumes_to_jobs(
    resume_data: list[tuple[str, np.ndarray, set[str]]],
    records: list[dict],
) -> list[dict]:
    rows = []
    for rec in records:
        job_vec = np.array(rec["vector"], dtype=np.float32)
        job_text = f"{rec.get('subject', '')} {rec.get('body', '')}"
        job_skills = extract_skills(job_text)

        per_resume = []
        best_score = 0.0
        for resume_name, resume_vec, resume_skills in resume_data:
            score = cosine_similarity(resume_vec, job_vec)
            missing = sorted(job_skills - resume_skills)
            per_resume.append((resume_name, round(score * 100, 2), missing))
            best_score = max(best_score, score)

        per_resume.sort(key=lambda x: x[1], reverse=True)
        matching_names = ", ".join(f"{name} ({sc}%)" for name, sc, _ in per_resume)

        all_missing: dict[str, list[str]] = {}
        for name, _sc, miss in per_resume:
            all_missing[name] = miss

        missing_summary_parts = []
        for name, miss in all_missing.items():
            if miss:
                missing_summary_parts.append(f"{name}: {', '.join(miss)}")
        missing_summary = " | ".join(missing_summary_parts) if missing_summary_parts else "None"

        total = len(per_resume)
        buckets = {"90-100%": 0, "80-90%": 0, "70-80%": 0, "60-70%": 0, "Below 60%": 0}
        for _, sc, _ in per_resume:
            if sc >= 90:
                buckets["90-100%"] += 1
            elif sc >= 80:
                buckets["80-90%"] += 1
            elif sc >= 70:
                buckets["70-80%"] += 1
            elif sc >= 60:
                buckets["60-70%"] += 1
            else:
                buckets["Below 60%"] += 1
        bucket_summary = ", ".join(
            f"{count}/{total} ({label})" for label, count in buckets.items() if count > 0
        )

        top_resume_names = [name for name, sc, _ in per_resume if sc >= 60]
        if not top_resume_names:
            top_resume_names = [per_resume[0][0]] if per_resume else []

        sender_first = rec.get("sender_name", "").split()[0] if rec.get("sender_name", "").strip() else "Hi"
        subject_line = rec.get("subject", "the open position")

        if len(top_resume_names) == 1:
            candidate_text = f"a strong candidate ({top_resume_names[0]})"
        elif len(top_resume_names) > 1:
            candidate_text = f"{len(top_resume_names)} strong candidates ({', '.join(top_resume_names)})"
        else:
            candidate_text = "a candidate"

        draft_reply = (
            f"Hi {sender_first},\n\n"
            f"Thank you for sharing the requirement for \"{subject_line}\".\n\n"
            f"We have {candidate_text} who closely match your requirements. "
            f"Please find the attached resume(s) for your review.\n\n"
            f"Let us know a good time to discuss availability and next steps.\n\n"
            f"Best regards"
        )

        rows.append({
            "best_similarity": round(best_score * 100, 2),
            "subject": rec.get("subject", ""),
            "sender_name": rec.get("sender_name", ""),
            "sender_email": rec.get("sender_email", _extract_email(rec.get("sender", ""))),
            "status": rec.get("status", ""),
            "job_skills": ", ".join(sorted(job_skills)),
            "matching_resumes": matching_names,
            "resume_match_summary": bucket_summary,
            "missing_skills": missing_summary,
            "draft_reply": draft_reply,
            "body": rec.get("body", ""),
        })

    rows.sort(key=lambda x: x["best_similarity"], reverse=True)
    return rows


# ---------------------------------------------------------------------------
# Excel export — one sheet per tech-stack folder
# ---------------------------------------------------------------------------

def to_excel_bytes(all_results: dict[str, list[dict]]) -> bytes:
    import openpyxl

    wb = openpyxl.Workbook()
    wb.remove(wb.active)

    headers = [
        "Rank", "Best Similarity %", "Subject", "Sender Name", "Sender Email",
        "Status", "Job Skills", "Matching Resumes (score)", "Resume Match Summary",
        "Missing Skills per Resume", "Draft Reply", "Body",
    ]

    for folder_name, rows in all_results.items():
        sheet_name = folder_name[:31]
        ws = wb.create_sheet(title=sheet_name)
        ws.append(headers)
        for col in range(1, len(headers) + 1):
            ws.cell(row=1, column=col).font = openpyxl.styles.Font(bold=True)

        for idx, row in enumerate(rows, start=1):
            ws.append([
                idx,
                row["best_similarity"],
                row["subject"],
                row["sender_name"],
                row["sender_email"],
                row["status"],
                row["job_skills"],
                row["matching_resumes"],
                row["resume_match_summary"],
                row["missing_skills"],
                row["draft_reply"],
                row["body"][:500],
            ])

        for col in ws.columns:
            max_len = max(len(str(cell.value or "")) for cell in col)
            ws.column_dimensions[col[0].column_letter].width = min(max_len + 2, 60)

    buf = BytesIO()
    wb.save(buf)
    return buf.getvalue()


# ---------------------------------------------------------------------------
# LinkedIn Profile Finder — helpers
# ---------------------------------------------------------------------------

def extract_jd_info(jd_text: str) -> dict:
    """Extract role, skills, location, and experience from a JD."""
    skills = extract_skills(jd_text)

    role = ""
    role_patterns = [
        r"(?:job\s*title|role|position|designation)\s*[:\-–]\s*(.+)",
        r"(?:looking\s+for|hiring)\s+(?:a|an)?\s*(.+?)(?:\.|,|\n)",
        r"^(.+?(?:developer|engineer|architect|analyst|consultant|manager|lead|admin|specialist|designer))",
    ]
    for pattern in role_patterns:
        match = re.search(pattern, jd_text, re.IGNORECASE | re.MULTILINE)
        if match:
            role = match.group(1).strip()[:100]
            break

    location = ""
    loc_patterns = [
        r"(?:location|city|based\s+(?:in|at)|work\s*location)\s*[:\-–]\s*(.+?)(?:\n|\.|\||,\s*(?:experience|skills))",
        r"(?:remote|onsite|hybrid|on-site)\s*(?:/\s*(?:remote|onsite|hybrid|on-site))*",
    ]
    for pattern in loc_patterns:
        match = re.search(pattern, jd_text, re.IGNORECASE)
        if match:
            location = match.group(1).strip() if match.lastindex else match.group(0).strip()
            location = location[:80]
            break

    exp_years = ""
    exp_match = re.search(r"(\d+)\+?\s*(?:to\s*\d+\s*)?(?:years?|yrs?)", jd_text, re.IGNORECASE)
    if exp_match:
        exp_years = exp_match.group(0).strip()

    return {
        "role": role,
        "skills": sorted(skills),
        "location": location,
        "experience": exp_years,
    }


def build_linkedin_search_queries(jd_info: dict, num_queries: int = 3) -> list[str]:
    """Build Google search queries targeting LinkedIn profiles."""
    queries = []
    role = jd_info.get("role", "")
    skills = jd_info.get("skills", [])
    location = jd_info.get("location", "")

    top_skills = skills[:5]
    skill_str = " ".join(f'"{s}"' for s in top_skills) if top_skills else ""

    if role and skill_str:
        q = f'site:linkedin.com/in/ {role} {skill_str}'
        if location:
            q += f' "{location}"'
        queries.append(q)

    if skill_str:
        q = f'site:linkedin.com/in/ {skill_str}'
        if location:
            q += f' "{location}"'
        queries.append(q)

    if role:
        secondary_skills = " ".join(f'"{s}"' for s in skills[5:10]) if len(skills) > 5 else ""
        q = f'site:linkedin.com/in/ {role}'
        if secondary_skills:
            q += f' {secondary_skills}'
        queries.append(q)

    return queries[:num_queries]


def search_google(query: str, num_results: int = 10) -> list[dict]:
    """Search Google and return LinkedIn profile results."""
    try:
        from googlesearch import search
        results = []
        for url in search(query, num_results=num_results, lang="en"):
            if "linkedin.com/in/" in url:
                name = _extract_name_from_linkedin_url(url)
                results.append({"name": name, "url": url, "query": query})
        return results
    except Exception as e:
        log.warning("Google search failed: %s", e)
        return []


def _extract_name_from_linkedin_url(url: str) -> str:
    """Extract a display name from a LinkedIn profile URL."""
    match = re.search(r"linkedin\.com/in/([^/?#]+)", url)
    if match:
        slug = match.group(1)
        slug = re.sub(r"-[a-f0-9]{6,}$", "", slug)
        name = slug.replace("-", " ").title()
        return name
    return url


def linkedin_results_to_excel(results: list[dict], jd_info: dict) -> bytes:
    """Export LinkedIn search results to an Excel file."""
    import openpyxl

    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "LinkedIn Profiles"

    ws.append(["#", "Name", "LinkedIn URL", "Search Query"])
    for col in range(1, 5):
        ws.cell(row=1, column=col).font = openpyxl.styles.Font(bold=True)

    for idx, r in enumerate(results, 1):
        ws.append([idx, r["name"], r["url"], r["query"]])

    info_ws = wb.create_sheet(title="JD Summary")
    info_ws.append(["Field", "Value"])
    info_ws.cell(row=1, column=1).font = openpyxl.styles.Font(bold=True)
    info_ws.cell(row=1, column=2).font = openpyxl.styles.Font(bold=True)
    info_ws.append(["Role", jd_info.get("role", "")])
    info_ws.append(["Skills", ", ".join(jd_info.get("skills", []))])
    info_ws.append(["Location", jd_info.get("location", "")])
    info_ws.append(["Experience", jd_info.get("experience", "")])

    for ws_item in [ws, info_ws]:
        for col in ws_item.columns:
            max_len = max(len(str(cell.value or "")) for cell in col)
            ws_item.column_dimensions[col[0].column_letter].width = min(max_len + 2, 80)

    buf = BytesIO()
    wb.save(buf)
    return buf.getvalue()


# ---------------------------------------------------------------------------
# Streamlit UI
# ---------------------------------------------------------------------------

@st.cache_resource
def load_model():
    return SentenceTransformer(EMBED_MODEL_NAME)


def tab_resume_matcher():
    """Tab 1: Resume ↔ Job Email Matcher"""
    st.header("Resume ↔ Job Email Matcher")
    st.write(
        "Upload a **ZIP file** with folders named by tech stack "
        "(e.g. `Java/`, `Python/`, `.NET/`), each containing resumes (PDF/DOCX). "
        "You'll get one Excel sheet per folder with ranked job matches + missing skills."
    )

    uploaded = st.file_uploader("Upload Resume ZIP", type=["zip"])

    if uploaded is not None:
        with st.spinner("Extracting ZIP..."):
            folder_resumes = extract_zip(uploaded)

        if not folder_resumes:
            st.error("No valid resumes (PDF/DOCX) found inside the ZIP.")
            return

        for folder, resumes in folder_resumes.items():
            st.success(f"**{folder}** — {len(resumes)} resume(s): {', '.join(r[0] for r in resumes)}")

        records = load_all_vectors()
        if not records:
            st.error("No job vectors found. Run `daily_vectorize.py` first.")
            return

        st.info(f"Loaded {len(records)} job email vectors from `{VECTOR_DIR}/`")

        model = load_model()
        all_results: dict[str, list[dict]] = {}

        progress = st.progress(0, text="Processing folders...")
        folder_names = list(folder_resumes.keys())

        for i, folder in enumerate(folder_names):
            resumes = folder_resumes[folder]
            log.info("Processing folder '%s' with %d resumes", folder, len(resumes))
            progress.progress((i) / len(folder_names), text=f"Processing {folder}...")

            resume_data = []
            for fname, text in resumes:
                vec = model.encode(text[:8000])
                skills = extract_skills(text)
                resume_data.append((fname, np.array(vec, dtype=np.float32), skills))

            matched = match_resumes_to_jobs(resume_data, records)
            all_results[folder] = matched

            st.subheader(f"{folder} — Top 10 matches")
            preview = []
            for r in matched[:10]:
                preview.append({
                    "Similarity %": r["best_similarity"],
                    "Subject": r["subject"],
                    "Sender Email": r["sender_email"],
                    "Resume Match Summary": r["resume_match_summary"],
                    "Matching Resumes": r["matching_resumes"],
                    "Missing Skills": r["missing_skills"][:100],
                })
            st.table(preview)

        progress.progress(1.0, text="Done!")

        with st.spinner("Generating Excel..."):
            excel_bytes = to_excel_bytes(all_results)
            log.info("Excel generated with %d sheets", len(all_results))

        st.download_button(
            label="Download Full Results (Excel — one sheet per tech stack)",
            data=excel_bytes,
            file_name="job_matches.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        )


def tab_linkedin_finder():
    """Tab 2: LinkedIn Profile Finder"""
    st.header("LinkedIn Profile Finder")
    st.write(
        "Paste a **Job Description** below. The tool will extract role, skills, and location, "
        "then search Google for matching **LinkedIn profiles**."
    )

    jd_text = st.text_area(
        "Paste Job Description / Requirements",
        height=250,
        placeholder="e.g. Looking for a Senior Python Developer with 5+ years experience in AWS, Django, PostgreSQL. Location: Hyderabad...",
    )

    num_results = st.slider("Max profiles to find", min_value=5, max_value=50, value=15, step=5)

    if st.button("Find LinkedIn Profiles", type="primary"):
        if not jd_text.strip():
            st.warning("Please paste a job description first.")
            return

        with st.spinner("Extracting role, skills, and location from JD..."):
            jd_info = extract_jd_info(jd_text)

        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Role", jd_info["role"] or "Not detected")
        with col2:
            st.metric("Experience", jd_info["experience"] or "Not specified")
        with col3:
            st.metric("Location", jd_info["location"] or "Not specified")

        if jd_info["skills"]:
            st.write("**Skills detected:**", ", ".join(jd_info["skills"]))
        else:
            st.warning("No skills detected. Try a more detailed JD.")
            return

        queries = build_linkedin_search_queries(jd_info)

        st.write("---")
        st.subheader("Search Results")

        all_profiles = []
        seen_urls = set()

        progress = st.progress(0, text="Searching Google for LinkedIn profiles...")

        for i, query in enumerate(queries):
            progress.progress((i + 1) / len(queries), text=f"Searching: query {i + 1}/{len(queries)}...")
            st.caption(f"Query: `{query}`")

            results = search_google(query, num_results=num_results)
            for r in results:
                if r["url"] not in seen_urls:
                    seen_urls.add(r["url"])
                    all_profiles.append(r)

            if i < len(queries) - 1:
                time.sleep(2)

        progress.progress(1.0, text="Done!")

        if not all_profiles:
            st.warning(
                "No LinkedIn profiles found. This can happen if Google is blocking automated searches. "
                "Try again in a few minutes or reduce the number of results."
            )

            st.write("**Manual search links** (click to open in browser):")
            for query in queries:
                google_url = f"https://www.google.com/search?q={urllib.parse.quote(query)}"
                st.markdown(f"[{query}]({google_url})")
            return

        st.success(f"Found **{len(all_profiles)}** LinkedIn profiles")

        for idx, profile in enumerate(all_profiles, 1):
            st.markdown(f"**{idx}. [{profile['name']}]({profile['url']})**")

        st.write("---")

        excel_bytes = linkedin_results_to_excel(all_profiles, jd_info)
        st.download_button(
            label=f"Download {len(all_profiles)} Profiles (Excel)",
            data=excel_bytes,
            file_name="linkedin_profiles.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        )


def main():
    st.set_page_config(page_title="VT AI Marketing Tool", page_icon="🔍", layout="wide")
    st.title("VT AI Marketing Tool")

    tab1, tab2 = st.tabs(["Resume ↔ Job Matcher", "LinkedIn Profile Finder"])

    with tab1:
        tab_resume_matcher()

    with tab2:
        tab_linkedin_finder()


if __name__ == "__main__":
    main()
