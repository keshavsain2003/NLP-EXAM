"""
STEP 1: DATA COLLECTION (scraper)

Downloads every source listed in data/sources.csv and saves:
  - the raw file      -> data/raw/<source_id>.html or .pdf
  - the clean text    -> data/text/<source_id>.txt
  - one metadata row  -> data/metadata.csv  (url, organisation, date fetched, ...)

Rules we follow (legal + polite scraping):
  - only public pages, no login, no personal data
  - we check robots.txt before downloading
  - we wait 2 seconds between requests

Run from the project folder:
    python scraper/scrape.py
"""

import csv
import time
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlparse
from urllib.robotparser import RobotFileParser

import requests
import trafilatura
from pypdf import PdfReader

# Folders
ROOT = Path(__file__).resolve().parent.parent
SOURCES = ROOT / "data" / "sources.csv"
RAW_DIR = ROOT / "data" / "raw"
TEXT_DIR = ROOT / "data" / "text"
META_FILE = ROOT / "data" / "metadata.csv"

RAW_DIR.mkdir(parents=True, exist_ok=True)
TEXT_DIR.mkdir(parents=True, exist_ok=True)

USER_AGENT = "Mozilla/5.0 (student NLP exam project, SRH Heidelberg; polite scraper)"
DELAY_SECONDS = 2


# STEP 1.1: robots.txt check
# robots.txt is a file where a website says which pages bots may read.
_robots_cache = {}

def allowed_by_robots(url):
    parts = urlparse(url)
    base = f"{parts.scheme}://{parts.netloc}"
    if base not in _robots_cache:
        rp = RobotFileParser()
        try:
            r = requests.get(base + "/robots.txt", headers={"User-Agent": USER_AGENT}, timeout=10)
            rp.parse(r.text.splitlines() if r.status_code == 200 else [])
        except requests.RequestException:
            rp.parse([])          # robots.txt unreachable -> treat as allowed
        _robots_cache[base] = rp
    return _robots_cache[base].can_fetch(USER_AGENT, url)


# STEP 1.2: turn the downloaded file into plain text
def html_to_text(html):
    # trafilatura removes menus, cookie banners and footers, and keeps the main content
    text = trafilatura.extract(html, include_tables=True, favor_recall=True)
    return text or ""

def pdf_to_text(pdf_path):
    reader = PdfReader(pdf_path)
    pages = []
    for i, page in enumerate(reader.pages, start=1):
        page_text = page.extract_text() or ""
        if page_text.strip():
            pages.append(f"[PAGE {i}]\n{page_text.strip()}")
    return "\n\n".join(pages)


# STEP 1.3: download one source
def fetch(row):
    url = row["url"]
    if not allowed_by_robots(url):
        return "blocked_by_robots", None, ""

    try:
        r = requests.get(url, headers={"User-Agent": USER_AGENT}, timeout=30)
    except requests.RequestException as e:
        return f"error: {type(e).__name__}", None, ""

    if r.status_code != 200:
        return f"http_{r.status_code}", None, ""

    # Decide the format from the server's answer, not only from the URL
    is_pdf = "pdf" in r.headers.get("Content-Type", "").lower() or url.lower().endswith(".pdf")

    if is_pdf:
        raw_path = RAW_DIR / f"{row['source_id']}.pdf"
        raw_path.write_bytes(r.content)
        text = pdf_to_text(raw_path)
        fmt = "pdf"
    else:
        raw_path = RAW_DIR / f"{row['source_id']}.html"
        raw_path.write_text(r.text, encoding="utf-8")
        text = html_to_text(r.text)
        fmt = "html"

    if len(text) < 200:
        return "too_little_text", fmt, text   # probably a JavaScript page -> save it manually as PDF
    return "ok", fmt, text


# STEP 1.4: run over all sources and write the metadata table
def main():
    with open(SOURCES, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    # INCREMENTAL: sources already downloaded successfully are kept as they are (same text, same fetch date)
    previous = {}
    if META_FILE.exists():
        with open(META_FILE, newline="", encoding="utf-8") as f:
            previous = {r["source_id"]: r for r in csv.DictReader(f)}

    todo = [r for r in rows if not (previous.get(r["source_id"], {}).get("status") == "ok"
                                    and (TEXT_DIR / f"{r['source_id']}.txt").exists())]
    print(f"Sources in list: {len(rows)}  |  already downloaded: {len(rows) - len(todo)}  |  to download now: {len(todo)}\n")
    meta_rows = [previous[r["source_id"]] for r in rows if r not in todo]

    for i, row in enumerate(todo, start=1):
        status, fmt, text = fetch(row)
        fetched_at = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")

        if text:
            (TEXT_DIR / f"{row['source_id']}.txt").write_text(text, encoding="utf-8")

        meta_rows.append({
            "source_id": row["source_id"],
            "url": row["url"],
            "organisation": row["organisation"],
            "source_type": row["source_type"],
            "topic": row["topic"],
            "format": fmt or row["format"],
            "fetched_at": fetched_at,
            "status": status,
            "n_characters": len(text),
        })
        print(f"[{i:2d}/{len(todo)}] {status:<18} {len(text):>7} chars  {row['source_id']}")
        time.sleep(DELAY_SECONDS)

    with open(META_FILE, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(meta_rows[0].keys()))
        writer.writeheader()
        writer.writerows(meta_rows)

    order = {r["source_id"]: i for i, r in enumerate(rows)}
    meta_rows.sort(key=lambda r: order[r["source_id"]])
    ok = sum(r["status"] == "ok" for r in meta_rows)
    print(f"\nDone: {ok}/{len(rows)} sources OK. Metadata saved to {META_FILE.relative_to(ROOT)}")
    failed = [r["source_id"] for r in meta_rows if r["status"] != "ok"]
    if failed:
        print("Not OK (save these manually as PDF from the browser):", ", ".join(failed))


if __name__ == "__main__":
    main()
