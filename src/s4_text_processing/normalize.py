"""
DataBank - Stage 4: Text Normalization
=======================================
Normalizes Arabic text for all segments in the database.
"""

import os
import re
import sys
import uuid
import time
import argparse
from pathlib import Path
from datetime import datetime
from tqdm import tqdm
from dotenv import load_dotenv

# Ensure project root is in sys.path so 'src' package is importable
_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

# Load config/.env before accessing os.getenv
_env_path = Path(__file__).parent.parent.parent / "config" / ".env"
load_dotenv(_env_path)

import psycopg2
from src.utils.logger import get_logger
from src.utils.db import execute, execute_many, test_connection, validate_env

log = get_logger("s4_normalize")

# ============================================================
#  CONFIG
# ============================================================

DATABASE_URL = os.getenv("DATABASE_URL")
BATCH_SIZE = 500  # DB update batch size

# ============================================================
#  ARABIC NORMALIZATION REGEX
# ============================================================

DIACRITICS = re.compile("[\u064B-\u065F\u0670\u06D6-\u06DC\u06DF-\u06E4\u06E7\u06E8\u06EA-\u06ED]")
TATWEEL = "\u0640"
ZERO_WIDTH = re.compile("[\u200B\u200C\u200D\u200E\u200F\u202A\u202B\u202C\u202D\u202E\uFEFF]")
WHISPER_BRACKETS = re.compile(r"\[(?:music|موسيقى|applause|تصفيق|laughter|ضحك|silence|صمت|noise|inaudible|غير مسموع|blank_audio|NO_TRANSCRIPT)\]", re.IGNORECASE)
LATIN_CHARS = re.compile(r"[a-zA-Z]")
ISOLATED_LATIN = re.compile(r"\b[a-zA-Z]{1,2}\b")

# ============================================================
#  NORMALIZATION HELPERS
# ============================================================

def normalize_text(text):
    if not text: return ""
    text = ZERO_WIDTH.sub("", text)
    text = WHISPER_BRACKETS.sub("", text)
    text = DIACRITICS.sub("", text)
    text = text.replace(TATWEEL, "")
    # Alef variants
    for char in "\u0623\u0625\u0622\u0671":
        text = text.replace(char, "\u0627")
    # Alef Maqsura to Yaa (final)
    text = re.sub(r"\u0649(?=\s|$|[^\u0600-\u06FF])", "\u064A", text)
    # Punctuation
    text = text.replace("\u060C", "،").replace("\u061B", "؛").replace("\u061F", "؟")
    text = text.replace("\u201C", '"').replace("\u201D", '"').replace("\u2018", "'").replace("\u2019", "'")
    text = re.sub(r"[\.\!؛؟]{2,}", lambda m: m.group(0)[0], text)
    # Isolated Latin fragments
    if len(LATIN_CHARS.findall(text)) / max(len(text), 1) < 0.5:
        text = ISOLATED_LATIN.sub("", text)
    # Whitespace
    text = re.sub(r"\s+", " ", text).strip()
    return text

# ============================================================
#  CORE LOGIC
# ============================================================

def process_normalization(source_ids=None):
    """Fetches, normalizes, and saves segments."""
    sql = "SELECT id, text FROM segments WHERE text_normalized IS NULL AND text IS NOT NULL AND text != ''"
    params = []
    if source_ids:
        placeholders = ", ".join(["%s"] * len(source_ids))
        sql += f" AND source_id IN ({placeholders})"
        params.extend(source_ids)
    sql += " ORDER BY created_at"
    
    segments = execute(sql, tuple(params), fetch=True)
    if not segments:
        return 0

    total = len(segments)
    batch = []
    total_processed = 0
    total_changed = 0
    t0 = time.time()

    # Determine 10% logging step
    log_step = max(1, total // 10)

    pbar = tqdm(segments, desc="  Normalizing", unit="seg", bar_format="  Normalizing |{bar:40}| {n_fmt}/{total_fmt}", file=sys.stdout, dynamic_ncols=True)
    
    for i, (seg_id, text) in enumerate(pbar):
        normalized = normalize_text(text)
        if normalized != text:
            total_changed += 1
        
        batch.append((normalized, seg_id))
        total_processed += 1

        # Periodic log summary every 10%
        if i > 0 and i % log_step == 0:
            pct = (i / total) * 100
            log.info(f"    [{pct:2.0f}%] {i}/{total} segments processed...")

        if len(batch) >= BATCH_SIZE:
            execute_many("UPDATE segments SET text_normalized = %s WHERE id = %s", batch)
            batch = []

    if batch:
        execute_many("UPDATE segments SET text_normalized = %s WHERE id = %s", batch)

    elapsed = time.time() - t0
    log.info(f"  [100%] {total}/{total} segments processed... done")
    print(f"  Result: {total_processed} processed, {total_changed} updated in {elapsed:.1f}s")
    
    return total_processed

def main():
    import argparse
    parser = argparse.ArgumentParser(description="DataBank Stage 4: Text Normalization")
    parser.add_argument("--source-ids", nargs="+", type=str, help="Source IDs to process")
    args = parser.parse_args()

    print("\n" + "┌" + "─"*50 + "┐")
    print(f"│  Stage 4: Text Normalization  [{datetime.now().strftime('%H:%M:%S')}]  │")
    print("└" + "─"*50 + "┘")

    validate_env(required=["DATABASE_URL"])
    if not test_connection():
        sys.exit(1)

    run_id = str(uuid.uuid4())
    execute("INSERT INTO pipeline_runs (id, stage, status, started_at) VALUES (%s, %s, %s, %s)",
            (run_id, "s4_text_processing", "running", datetime.now()))

    try:
        count = process_normalization(source_ids=args.source_ids)
        execute("UPDATE pipeline_runs SET status=%s, segments_processed=%s, completed_at=%s WHERE id=%s",
                ("completed", count, datetime.now(), run_id))
        print(f"  Stage 4 complete in {time.time()}s") # Time will be rounded in run.py
    except Exception as e:
        log.error(f"Stage 4 failed: {e}", exc_info=True)
        execute("UPDATE pipeline_runs SET status=%s, error_message=%s, completed_at=%s WHERE id=%s",
                ("failed", str(e), datetime.now(), run_id))
        sys.exit(1)

if __name__ == "__main__":
    main()
